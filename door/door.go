// Package door is the HTTP front harnesses think through: it speaks the
// Messages-API shape API-compatible harnesses already speak (health check,
// key auth, streaming as SSE, one-shot as JSON) and translates each
// request into one plane call. The door custodies nothing — no provider
// credential exists here; a keyless or wrong-key request dies at the door
// with zero plane deliveries — and it is where metering surfaces, because
// usage rides reply headers it can read without touching a body.
package door

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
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
	return mux, nil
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
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"authentication_error","message":"a realm key is required"}}`))
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 8<<20))
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	var req anthropicRequest
	if err := json.Unmarshal(body, &req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"body does not decode"}}`))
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
	planeBody, err := wire.EncodeTranscript(t)
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"no messages"}}`))
		return
	}

	subject := client.AnycastSubject("chat")
	if d.Route != nil {
		s, err := d.Route(req.Model)
		if err != nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"type":"error","error":{"type":"api_error","message":"no route for the model name"}}`))
			return
		}
		subject = s
	}
	timeout := d.Timeout
	if timeout == 0 {
		timeout = 120 * time.Second
	}

	// The plane call: the door streams from the plane regardless and
	// shapes the HTTP reply to the harness's wish — SSE or one JSON body.
	res, err := client.Collect(d.Conn, subject, planeBody, true, timeout)
	if err != nil && !res.Complete && res.Text == "" {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"api_error","message":"the plane did not answer"}}`))
		return
	}

	if !req.Stream {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "msg_realm", "type": "message", "role": "assistant",
			"model":       req.Model,
			"content":     []map[string]any{{"type": "text", "text": res.Text}},
			"stop_reason": "end_turn", "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": len(t.Messages), "output_tokens": res.UsageOut},
		})
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	ev := func(event string, data map[string]any) {
		j, _ := json.Marshal(data)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, j)
		if fl != nil {
			fl.Flush()
		}
	}
	ev("message_start", map[string]any{"type": "message_start", "message": map[string]any{
		"id": "msg_realm", "type": "message", "role": "assistant", "model": req.Model,
		"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
		"usage": map[string]int{"input_tokens": len(t.Messages), "output_tokens": 0}}})
	ev("content_block_start", map[string]any{"type": "content_block_start", "index": 0,
		"content_block": map[string]any{"type": "text", "text": ""}})
	ev("content_block_delta", map[string]any{"type": "content_block_delta", "index": 0,
		"delta": map[string]any{"type": "text_delta", "text": res.Text}})
	ev("content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
	ev("message_delta", map[string]any{"type": "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn", "stop_sequence": nil},
		"usage": map[string]int{"output_tokens": res.UsageOut}})
	ev("message_stop", map[string]any{"type": "message_stop"})
}

// contentText reads a Messages-API content value: a bare string, or an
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
