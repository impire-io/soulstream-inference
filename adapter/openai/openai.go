// Package openai speaks the Chat Completions dialect: one transcript
// becomes one POST /v1/chat/completions, the server's SSE is consumed as it
// arrives, and every content delta is emitted the moment it exists. Nothing
// is buffered — output already emitted stands with the caller even when the
// stream fails afterwards, which is the reply grammar's contract rather
// than an optimisation.
//
// The dialect is not one provider. OpenAI, Ollama, vLLM, LM Studio and
// llama.cpp all answer this shape, which is why the adapter refuses to
// assume a public endpoint: a BaseURL without a key is a local runtime and
// is served keyless, a key without a BaseURL is the public API, and neither
// is a half-configured adapter that can only fail.
//
// The credential is construction-time config. Nothing here reads an
// environment variable or a secret store: the deployment resolves the key
// from the instance's own custody tree and hands it to New (design 0001 §4,
// the custody line).
package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/impire-io/soulstream-inference/internal/providercode"
	"github.com/impire-io/soulstream-inference/wire"
)

// Error codes this adapter may put on an error terminator, beyond wire's
// own. They live outside wire because wire's vocabulary is
// provider-agnostic: the grammar names conditions the plane itself can
// reach, and a provider refusing a credential is not one of them. The
// instance carries a *wire.StreamError's code verbatim, so an adapter's own
// word travels the wire without wire having to know it. The literal is
// shared with every other adapter (internal/providercode) so the string a
// caller matches on cannot drift between providers.
const (
	ErrCodeProviderAuth        = providercode.Auth
	ErrCodeProviderRateLimited = providercode.RateLimited
)

const defaultBaseURL = "https://api.openai.com"

// doneMarker terminates a Chat Completions stream. Its absence is what
// separates a finished generation from a truncated one — this dialect has
// no other terminal event, so the marker carries the whole weight.
const doneMarker = "[DONE]"

// Config declares one Chat Completions adapter. A half-configured server is
// refused at construction, never defaulted into existence.
type Config struct {
	// APIKey is the credential the deployment resolved from custody.
	// Optional when BaseURL is explicit: a local runtime authenticates
	// nobody, and inventing a bearer token for it would be a lie the
	// server has to reject.
	APIKey string
	// BaseURL overrides the endpoint. Zero: the public OpenAI API, which
	// is only reachable with a key.
	BaseURL string
	// Model is the one model this adapter wraps. Required.
	Model string
	// MaxTokens bounds one generation unless the transcript's params
	// override it. Zero: the field is omitted and the server's own
	// default stands — unlike the Messages API, max_tokens is optional
	// here, so a default invented at this layer would be a cap nobody
	// asked for.
	MaxTokens int
	// HTTPClient carries the calls. Zero: a client with no timeout of its
	// own — a client-level timeout bounds the whole body read and would cut
	// a long stream mid-flight; the instance's RunTimeout bounds a
	// generation through the context instead.
	HTTPClient *http.Client
}

// Adapter wraps one model behind the Chat Completions API. Zero value is
// unusable; use New.
type Adapter struct {
	apiKey    string
	baseURL   string
	model     string
	maxTokens int
	client    *http.Client
}

// New refuses a model-less adapter, and refuses a keyless one that would
// point at the public API: that combination has no reachable server behind
// it, so accepting it only moves the failure to the first request.
func New(cfg Config) (*Adapter, error) {
	if cfg.Model == "" {
		return nil, fmt.Errorf("openai: a model is required — one adapter wraps exactly one model")
	}
	if cfg.APIKey == "" && cfg.BaseURL == "" {
		return nil, fmt.Errorf("openai: a keyless adapter needs an explicit base URL — a local runtime is served without a key, the public API is not")
	}
	a := &Adapter{
		apiKey:    cfg.APIKey,
		baseURL:   strings.TrimSuffix(cfg.BaseURL, "/"),
		model:     cfg.Model,
		maxTokens: cfg.MaxTokens,
		client:    cfg.HTTPClient,
	}
	if a.baseURL == "" {
		a.baseURL = defaultBaseURL
	}
	if a.client == nil {
		a.client = &http.Client{}
	}
	return a, nil
}

// Model names what this adapter wraps.
func (a *Adapter) Model() string { return a.model }

// Generate runs one inference over the whole transcript in order. The
// request always asks for a stream, whatever reply shape the caller wished
// for: the instance decides the caller's shape, and a streamed provider call
// is what lets a chunk reach the caller before the generation finishes.
func (a *Adapter) Generate(ctx context.Context, t wire.Transcript, emit func(chunk []byte) error) (wire.Final, error) {
	body, err := a.request(t)
	if err != nil {
		return wire.Final{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return wire.Final{}, fmt.Errorf("openai: build request: %w: %w", err, &wire.StreamError{Code: wire.ErrCodeBadRequest})
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if a.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+a.apiKey)
	}

	resp, err := a.client.Do(req)
	if err != nil {
		return wire.Final{}, fmt.Errorf("openai: call: %w: %w", err, &wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode/100 != 2 {
		return wire.Final{}, statusError(resp)
	}
	return consume(resp.Body, emit)
}

// chatRequest is the dialect's request shape. System messages travel as
// ordinary messages here — this API has no top-level system field, which is
// the one structural disagreement with the Messages API.
type chatRequest struct {
	Model         string         `json:"model"`
	Messages      []chatMessage  `json:"messages"`
	Stream        bool           `json:"stream"`
	StreamOptions *streamOptions `json:"stream_options,omitempty"`
	MaxTokens     int            `json:"max_tokens,omitempty"`
	Temperature   *float64       `json:"temperature,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// streamOptions asks for the final usage chunk. Servers that do not know
// the field ignore it and simply report no usage; the consumer tolerates
// that rather than requiring it.
type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// request translates one transcript. The mapping is deliberately flat: no
// merging of adjacent turns, no reordering, no attribution folded into text
// — Participant is data the record keeps, and writing it into the prompt
// would make it prompting [O: the dialect has no attribution field]. System
// messages keep their position in the list rather than being hoisted and
// joined, because here they are messages and position is meaning.
func (a *Adapter) request(t wire.Transcript) ([]byte, error) {
	req := chatRequest{
		Model:         a.model,
		Stream:        true,
		StreamOptions: &streamOptions{IncludeUsage: true},
		MaxTokens:     a.maxTokens,
	}
	for _, m := range t.Messages {
		switch m.Role {
		case "system":
			// An empty system message is no instruction; it would reach the
			// model as noise.
			if m.Text == "" {
				continue
			}
			req.Messages = append(req.Messages, chatMessage{Role: "system", Content: m.Text})
		case "assistant":
			req.Messages = append(req.Messages, chatMessage{Role: "assistant", Content: m.Text})
		default:
			// An unrecognised role is the caller's word for "someone said
			// this"; user is the only role that carries it without claiming
			// the model itself said it.
			req.Messages = append(req.Messages, chatMessage{Role: "user", Content: m.Text})
		}
	}
	if len(req.Messages) == 0 {
		return nil, fmt.Errorf("openai: a transcript with no messages has nothing to answer: %w",
			&wire.StreamError{Code: wire.ErrCodeBadRequest})
	}

	// Params are provider request properties; the plane forwarded them
	// uninterpreted and this is where they land.
	if n, ok := wire.NumberParam(t.Params, "max_tokens"); ok && n > 0 {
		req.MaxTokens = int(n)
	}
	if temp, ok := wire.NumberParam(t.Params, "temperature"); ok {
		// Passed through as given. Some models on this dialect refuse a
		// non-default temperature with a 400 — the parameter belongs to the
		// caller's model choice, so the adapter forwards rather than filters.
		req.Temperature = &temp
	}
	// params["effort"] has no provider mapping yet [O]. Its home in this
	// dialect is reasoning_effort with its own level vocabulary
	// (minimal|low|medium|high), and the servers that speak the dialect
	// without being OpenAI mostly do not know the field at all. Deciding
	// which of the plane's words means which level is a naming decision, not
	// a translation, so effort is dropped silently until it is made.
	return json.Marshal(req)
}

// chatChunk is one streamed event. The dialect has no event-type
// discriminator: a chunk is told apart by which of its fields are present,
// so the ones that decide are pointers.
type chatChunk struct {
	Choices []struct {
		Delta struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
	Error *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
		Code    string `json:"code"`
	} `json:"error"`
}

var dataPrefix = []byte("data:")

// consume reads the server's event stream, emitting each content delta as it
// arrives. A stream that ends without the [DONE] marker fails even when the
// read itself succeeded: short text reported complete is the one outcome
// this plane refuses, and only the marker proves it was not.
func consume(body io.Reader, emit func(chunk []byte) error) (wire.Final, error) {
	var final wire.Final
	emitted := 0
	done := false

	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if !bytes.HasPrefix(line, dataPrefix) {
			continue
		}
		payload := bytes.TrimSpace(line[len(dataPrefix):])
		if string(payload) == doneMarker {
			done = true
			break
		}
		var ev chatChunk
		if err := json.Unmarshal(payload, &ev); err != nil {
			return final, fmt.Errorf("openai: undecodable stream event: %w: %w", err,
				&wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
		}
		if ev.Error != nil {
			return final, fmt.Errorf("openai: stream error %q: %s: %w", ev.Error.Type, ev.Error.Message,
				&wire.StreamError{Code: eventErrorCode(ev.Error.Type, ev.Error.Code)})
		}
		// The usage chunk carries no choices; a server that reports usage
		// per chunk instead is read the same way, last word winning.
		if ev.Usage != nil && ev.Usage.CompletionTokens > 0 {
			final.UsageIn = ev.Usage.PromptTokens
			final.UsageOut = ev.Usage.CompletionTokens
		}
		if len(ev.Choices) == 0 {
			continue
		}
		choice := ev.Choices[0]
		if choice.Delta.Content != "" {
			if err := emit([]byte(choice.Delta.Content)); err != nil {
				return final, err
			}
			emitted++
		}
		if choice.FinishReason != "" {
			final.StopReason = stopReason(choice.FinishReason)
		}
	}
	if err := sc.Err(); err != nil {
		return final, fmt.Errorf("openai: stream broke after %d chunks: %w: %w", emitted, err,
			&wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
	}
	if !done {
		return final, fmt.Errorf("openai: stream ended after %d chunks without %s: %w", emitted, doneMarker,
			&wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
	}
	return final, nil
}

// stopReason maps the dialect's vocabulary onto the grammar's. Two words
// have grammar equivalents; everything else — content_filter, tool_calls,
// and whatever a non-OpenAI server invents — travels verbatim, because a
// caller that can act on one should read the server's own word rather than
// a lossy translation into a vocabulary that has none.
func stopReason(provider string) string {
	switch provider {
	case "stop":
		return wire.StopEnd
	case "length":
		return wire.StopMaxTokens
	}
	return provider
}

// statusError maps a non-2xx answer. The server's own message rides along —
// for a person reading an instance's logs, "incorrect API key provided" is
// the whole diagnosis and the code alone is not.
func statusError(resp *http.Response) error {
	detail, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
	code := wire.ErrCodeBackendUnavailable
	switch resp.StatusCode {
	case http.StatusUnauthorized, http.StatusForbidden:
		code = ErrCodeProviderAuth
	case http.StatusTooManyRequests:
		code = ErrCodeProviderRateLimited
	case http.StatusBadRequest:
		// A 400 means THIS request was refused — a rejected parameter, a
		// transcript shape the model won't take. Another instance fails
		// identically, so backend_unavailable would tell the caller exactly
		// the wrong thing.
		code = wire.ErrCodeBadRequest
	}
	// 503, 502 from a proxy, and every other non-2xx land on
	// backend_unavailable: from the plane's side they are all "this instance
	// could not serve it".
	return fmt.Errorf("openai: provider answered %d: %s: %w", resp.StatusCode, bytes.TrimSpace(detail),
		&wire.StreamError{Code: code})
}

// eventErrorCode maps an error event — the mid-stream counterpart of a
// status code, and the shape an overloaded server takes once the response
// headers are already out. Both the type and the finer code are read: this
// dialect's servers disagree about which one carries the meaning.
func eventErrorCode(providerType, providerCode string) string {
	switch providerType {
	case "authentication_error", "permission_error":
		return ErrCodeProviderAuth
	case "rate_limit_error":
		return ErrCodeProviderRateLimited
	}
	// The finer code is read second because OpenAI's own credential refusal
	// arrives typed invalid_request_error and only the code names it.
	switch providerCode {
	case "invalid_api_key", "account_deactivated":
		return ErrCodeProviderAuth
	case "rate_limit_exceeded", "insufficient_quota":
		return ErrCodeProviderRateLimited
	}
	return wire.ErrCodeBackendUnavailable
}
