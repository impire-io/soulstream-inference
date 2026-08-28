// Package door is the HTTP front harnesses think through. It speaks the two
// shapes API-compatible harnesses already speak — the Messages API and Chat
// Completions — over one plane connection, and translates each request into
// one plane call. The door custodies nothing: no provider credential exists
// here; a keyless or wrong-key request dies at the door with zero plane
// deliveries. It is where metering surfaces, because usage rides reply
// headers it can read without touching a body.
//
// The two surfaces share everything except dialect. One Authorize decides
// who may think; each surface reads the key from the header its own clients
// send (X-Api-Key for the Messages API, Authorization: Bearer for Chat
// Completions), because which header carries the key is dialect, not policy.
package door

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/nats-io/nats.go"

	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/wire"
)

// Door serves the HTTP front over one plane connection.
type Door struct {
	// Conn carries the plane calls.
	Conn *nats.Conn
	// Authorize decides whether a presented key may think. Required —
	// an absent check is a refused construction, not an open door.
	Authorize func(key string) bool
	// Route resolves the request's model name to a plane subject. Nil
	// routes everything to the chat capability's anycast — the catalogue
	// wiring is the product's business, arriving with it.
	Route func(model string) (string, error)
	// Models lists the names GET /v1/models advertises. Nil answers an
	// empty list rather than an error: a door that cannot enumerate is
	// still a door. The catalogue wiring fills this in when it arrives,
	// from the same names Route resolves — the two must not disagree.
	Models func() []string
	// Timeout bounds one plane call. Zero: 120s.
	Timeout time.Duration
}

// Handler returns the door's HTTP handler.
func (d *Door) Handler() (http.Handler, error) {
	if d.Conn == nil || d.Authorize == nil {
		return nil, fmt.Errorf("door: a connection and an Authorize check are required")
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/hello", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("/v1/messages", d.messages)
	mux.HandleFunc("POST /v1/chat/completions", d.chatCompletions)
	mux.HandleFunc("GET /v1/models", d.models)
	return mux, nil
}

// What the plane call can refuse with, before any dialect dresses it. The
// three are distinct because they mean different things to a caller: fix the
// body, fix the model name, or try again later.
var (
	errNoMessages = errors.New("door: the request carries no messages")
	errNoRoute    = errors.New("door: no route for the model name")
	errNoAnswer   = errors.New("door: the plane did not answer")
)

// think is the shared middle of both dialects: encode the transcript, route
// the model name, call the plane. Everything on either side of it is
// dialect. The door always streams from the plane whatever the harness
// asked for, and shapes the HTTP reply to the wish afterwards.
func (d *Door) think(t wire.Transcript, model string) (wire.Result, error) {
	return d.thinkStream(t, model, nil)
}

// thinkStream is think with the plane's chunks surfaced as they arrive —
// what an SSE reply needs to actually stream instead of flattening the
// whole answer into one delta after it exists. Pre-flight failures (no
// messages, no route) surface before any chunk, so a handler can still
// answer them as HTTP statuses; a plane that dies mid-stream returns with
// the partial result and the chunks already delivered standing.
func (d *Door) thinkStream(t wire.Transcript, model string, onChunk func([]byte) error) (wire.Result, error) {
	planeBody, err := wire.EncodeTranscript(t)
	if err != nil {
		return wire.Result{}, errNoMessages
	}
	subject := client.AnycastSubject("chat")
	if d.Route != nil {
		s, err := d.Route(model)
		if err != nil {
			return wire.Result{}, errNoRoute
		}
		subject = s
	}
	timeout := d.Timeout
	if timeout == 0 {
		timeout = 120 * time.Second
	}
	var res wire.Result
	if onChunk == nil {
		res, err = client.Collect(d.Conn, subject, planeBody, true, timeout)
	} else {
		res, err = client.Stream(d.Conn, subject, planeBody, timeout, onChunk)
	}
	if err != nil && !res.Complete && res.Text == "" {
		return res, errNoAnswer
	}
	return res, nil
}

// messagesStopReason maps the plane's outcome into this dialect — the
// inverse of the adapter's translation, so a caller whose generation hit
// the cap is never told the model finished (short text marked complete is
// the founding failure mode, and it must not re-enter through a door).
func messagesStopReason(res wire.Result) string {
	if !res.Complete {
		return "error"
	}
	switch res.StopReason {
	case wire.StopEnd, "":
		return "end_turn"
	case wire.StopMaxTokens:
		return "max_tokens"
	}
	return res.StopReason
}

// bearerKey reads the key Chat Completions clients present. A malformed or
// absent header yields the empty string, which no realm key equals.
func bearerKey(r *http.Request) string {
	const prefix = "bearer "
	v := r.Header.Get("Authorization")
	if len(v) > len(prefix) && strings.EqualFold(v[:len(prefix)], prefix) {
		return strings.TrimSpace(v[len(prefix):])
	}
	return ""
}

func writeJSONError(w http.ResponseWriter, status int, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(body))
}

// anthropicRequest is the inbound Messages-API shape, read tolerantly:
// system and content each arrive as a plain string or as an array of text
// blocks depending on the harness — both forms read [the live harness
// sends system as blocks; the graduation probe measured it].
type anthropicRequest struct {
	Model    string          `json:"model"`
	Stream   bool            `json:"stream"`
	System   json.RawMessage `json:"system,omitempty"`
	Messages []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	} `json:"messages"`
}

func (d *Door) messages(w http.ResponseWriter, r *http.Request) {
	if !d.Authorize(r.Header.Get("X-Api-Key")) {
		writeJSONError(w, http.StatusUnauthorized,
			`{"type":"error","error":{"type":"authentication_error","message":"a realm key is required"}}`)
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 8<<20))
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	var req anthropicRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest,
			`{"type":"error","error":{"type":"invalid_request_error","message":"body does not decode"}}`)
		return
	}

	t := wire.Transcript{}
	if len(req.System) > 0 {
		if sys := contentText(req.System); sys != "" {
			t.Messages = append(t.Messages, wire.Message{Role: "system", Text: sys})
		}
	}
	for _, m := range req.Messages {
		t.Messages = append(t.Messages, wire.Message{Role: m.Role, Text: contentText(m.Content)})
	}

	if !req.Stream {
		res, err := d.think(t, req.Model)
		switch {
		case errors.Is(err, errNoMessages):
			writeJSONError(w, http.StatusBadRequest,
				`{"type":"error","error":{"type":"invalid_request_error","message":"no messages"}}`)
			return
		case errors.Is(err, errNoRoute):
			writeJSONError(w, http.StatusServiceUnavailable,
				`{"type":"error","error":{"type":"api_error","message":"no route for the model name"}}`)
			return
		case err != nil:
			writeJSONError(w, http.StatusServiceUnavailable,
				`{"type":"error","error":{"type":"api_error","message":"the plane did not answer"}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "msg_realm", "type": "message", "role": "assistant",
			"model":       req.Model,
			"content":     []map[string]any{{"type": "text", "text": res.Text}},
			"stop_reason": messagesStopReason(res), "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": res.UsageIn, "output_tokens": res.UsageOut},
		})
		return
	}

	// Streaming: the preamble goes out before the plane answers, and every
	// plane chunk becomes a delta the moment it arrives — the door relays a
	// stream, it does not flatten one. Pre-flight failures still surface as
	// HTTP statuses because they precede the first chunk.
	w.Header().Set("Content-Type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	ev := func(event string, data map[string]any) {
		j, _ := json.Marshal(data)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, j)
		if fl != nil {
			fl.Flush()
		}
	}
	started := false
	start := func() {
		if started {
			return
		}
		started = true
		ev("message_start", map[string]any{"type": "message_start", "message": map[string]any{
			"id": "msg_realm", "type": "message", "role": "assistant", "model": req.Model,
			"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": 0, "output_tokens": 0}}})
		ev("content_block_start", map[string]any{"type": "content_block_start", "index": 0,
			"content_block": map[string]any{"type": "text", "text": ""}})
	}
	res, err := d.thinkStream(t, req.Model, func(chunk []byte) error {
		start()
		ev("content_block_delta", map[string]any{"type": "content_block_delta", "index": 0,
			"delta": map[string]any{"type": "text_delta", "text": string(chunk)}})
		return nil
	})
	switch {
	case errors.Is(err, errNoMessages):
		writeJSONError(w, http.StatusBadRequest,
			`{"type":"error","error":{"type":"invalid_request_error","message":"no messages"}}`)
		return
	case errors.Is(err, errNoRoute):
		writeJSONError(w, http.StatusServiceUnavailable,
			`{"type":"error","error":{"type":"api_error","message":"no route for the model name"}}`)
		return
	case err != nil && !started:
		writeJSONError(w, http.StatusServiceUnavailable,
			`{"type":"error","error":{"type":"api_error","message":"the plane did not answer"}}`)
		return
	}
	start() // an empty completion still closes as a well-formed stream
	ev("content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
	ev("message_delta", map[string]any{"type": "message_delta",
		"delta": map[string]any{"stop_reason": messagesStopReason(res), "stop_sequence": nil},
		"usage": map[string]int{"input_tokens": res.UsageIn, "output_tokens": res.UsageOut}})
	ev("message_stop", map[string]any{"type": "message_stop"})
}

// openAIRequest is the inbound Chat Completions shape. Content reads as a
// bare string or as an array of parts, the same tolerance the Messages
// surface needs and for the same reason: clients disagree.
type openAIRequest struct {
	Model    string `json:"model"`
	Stream   bool   `json:"stream"`
	Messages []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	} `json:"messages"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options,omitempty"`
}

func (d *Door) chatCompletions(w http.ResponseWriter, r *http.Request) {
	if !d.Authorize(bearerKey(r)) {
		writeJSONError(w, http.StatusUnauthorized,
			`{"error":{"type":"authentication_error","code":"invalid_api_key","message":"a realm key is required"}}`)
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 8<<20))
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	var req openAIRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest,
			`{"error":{"type":"invalid_request_error","message":"body does not decode"}}`)
		return
	}

	t := wire.Transcript{}
	for _, m := range req.Messages {
		t.Messages = append(t.Messages, wire.Message{Role: transcriptRole(m.Role), Text: contentText(m.Content)})
	}

	created := time.Now().Unix()
	usageOf := func(res wire.Result) map[string]int {
		return map[string]int{
			"prompt_tokens":     res.UsageIn,
			"completion_tokens": res.UsageOut,
			"total_tokens":      res.UsageIn + res.UsageOut,
		}
	}

	if !req.Stream {
		res, err := d.think(t, req.Model)
		switch {
		case errors.Is(err, errNoMessages):
			writeJSONError(w, http.StatusBadRequest,
				`{"error":{"type":"invalid_request_error","message":"no messages"}}`)
			return
		case errors.Is(err, errNoRoute):
			writeJSONError(w, http.StatusServiceUnavailable,
				`{"error":{"type":"api_error","message":"no route for the model name"}}`)
			return
		case err != nil:
			writeJSONError(w, http.StatusServiceUnavailable,
				`{"error":{"type":"api_error","message":"the plane did not answer"}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "chatcmpl_realm", "object": "chat.completion",
			"created": created, "model": req.Model,
			"choices": []map[string]any{{
				"index":         0,
				"message":       map[string]any{"role": "assistant", "content": res.Text},
				"finish_reason": finishReason(res),
			}},
			"usage": usageOf(res),
		})
		return
	}

	// Streaming: every plane chunk becomes a delta the moment it arrives —
	// the door relays a stream, it does not flatten one.
	w.Header().Set("Content-Type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	chunk := func(fields map[string]any) {
		data := map[string]any{
			"id": "chatcmpl_realm", "object": "chat.completion.chunk",
			"created": created, "model": req.Model,
		}
		for k, v := range fields {
			data[k] = v
		}
		j, _ := json.Marshal(data)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", j)
		if fl != nil {
			fl.Flush()
		}
	}
	choice := func(delta map[string]any, finish any) map[string]any {
		return map[string]any{"choices": []map[string]any{
			{"index": 0, "delta": delta, "finish_reason": finish}}}
	}
	started := false
	res, err := d.thinkStream(t, req.Model, func(c []byte) error {
		if !started {
			started = true
			chunk(choice(map[string]any{"role": "assistant", "content": ""}, nil))
		}
		chunk(choice(map[string]any{"content": string(c)}, nil))
		return nil
	})
	switch {
	case errors.Is(err, errNoMessages):
		writeJSONError(w, http.StatusBadRequest,
			`{"error":{"type":"invalid_request_error","message":"no messages"}}`)
		return
	case errors.Is(err, errNoRoute):
		writeJSONError(w, http.StatusServiceUnavailable,
			`{"error":{"type":"api_error","message":"no route for the model name"}}`)
		return
	case err != nil && !started:
		writeJSONError(w, http.StatusServiceUnavailable,
			`{"error":{"type":"api_error","message":"the plane did not answer"}}`)
		return
	}
	if !started {
		chunk(choice(map[string]any{"role": "assistant", "content": ""}, nil))
	}
	chunk(choice(map[string]any{}, finishReason(res)))
	// Usage travels only when asked for, the way this dialect asks.
	if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
		chunk(map[string]any{"choices": []map[string]any{}, "usage": usageOf(res)})
	}
	_, _ = fmt.Fprintf(w, "data: [DONE]\n\n")
	if fl != nil {
		fl.Flush()
	}
}

func (d *Door) models(w http.ResponseWriter, r *http.Request) {
	if !d.Authorize(bearerKey(r)) {
		writeJSONError(w, http.StatusUnauthorized,
			`{"error":{"type":"authentication_error","code":"invalid_api_key","message":"a realm key is required"}}`)
		return
	}
	// Never nil: an empty catalogue answers `"data": []`, which decodes, and
	// not `null`, which makes a client's loop panic on a door that simply
	// has nothing to list yet.
	data := []map[string]any{}
	if d.Models != nil {
		created := time.Now().Unix()
		for _, name := range d.Models() {
			data = append(data, map[string]any{
				"id": name, "object": "model", "created": created, "owned_by": "soulstream",
			})
		}
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
}

// transcriptRole maps a Chat Completions role onto the transcript's. Only
// one needs mapping: developer is this dialect's own rename of system, so
// passing it through would land it on the adapter's unknown-role rule and
// demote an instruction to something someone merely said. Every other role
// travels verbatim — the adapter decides what an unknown one means, and the
// door has no better information than it does.
func transcriptRole(role string) string {
	if role == "developer" {
		return "system"
	}
	return role
}

// finishReason maps the plane's stop reason back into this dialect — the
// inverse of the adapter's translation. An incomplete result never reads
// "stop": a caller told the model finished when it was cut off is the
// silent truncation this plane exists to refuse, and it would enter through
// the door rather than the wire.
func finishReason(res wire.Result) string {
	if !res.Complete {
		return "error"
	}
	switch res.StopReason {
	case wire.StopMaxTokens:
		return "length"
	case wire.StopEnd, "":
		return "stop"
	}
	return res.StopReason
}

// contentText reads a content value in either dialect: a bare string, or an
// array of blocks whose text parts concatenate.
func contentText(raw json.RawMessage) string {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &blocks); err == nil {
		out := ""
		for _, b := range blocks {
			if b.Type == "text" {
				out += b.Text
			}
		}
		return out
	}
	return string(raw)
}
