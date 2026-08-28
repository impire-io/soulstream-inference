// Package anthropic is the first real provider adapter: one transcript
// becomes one Messages API request, the provider's SSE is consumed as it
// arrives, and every text delta is emitted the moment it exists. Nothing is
// buffered — output already emitted stands with the caller even when the
// stream fails afterwards, which is the reply grammar's contract rather than
// an optimisation.
//
// The credential is construction-time config. Nothing here reads an
// environment variable or a secret store: the deployment resolves the key
// from the instance's own custody tree and hands it to New (design 0001 §4,
// the custody line).
package anthropic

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

const (
	defaultBaseURL   = "https://api.anthropic.com"
	defaultVersion   = "2023-06-01"
	defaultMaxTokens = 4096
)

// Config declares one provider adapter. A half-configured provider is
// refused at construction, never defaulted into existence.
type Config struct {
	// APIKey is the provider credential the deployment resolved from
	// custody. Required.
	APIKey string
	// BaseURL overrides the provider endpoint. Zero: the public API.
	BaseURL string
	// Model is the one model this adapter wraps. Required.
	Model string
	// Version is the anthropic-version header. Zero: 2023-06-01.
	Version string
	// MaxTokens bounds one generation unless the transcript's params
	// override it. Zero: 4096.
	MaxTokens int
	// HTTPClient carries the calls. Zero: a client with no timeout of its
	// own — a client-level timeout bounds the whole body read and would cut
	// a long stream mid-flight; the instance's RunTimeout bounds a
	// generation through the context instead.
	HTTPClient *http.Client
}

// Adapter wraps one model behind the Messages API. Zero value is unusable;
// use New.
type Adapter struct {
	apiKey    string
	baseURL   string
	model     string
	version   string
	maxTokens int
	client    *http.Client
}

// New refuses anything less than a credential and a model.
func New(cfg Config) (*Adapter, error) {
	if cfg.APIKey == "" {
		return nil, fmt.Errorf("anthropic: an API key is required — the deployment resolves it from custody and hands it here")
	}
	if cfg.Model == "" {
		return nil, fmt.Errorf("anthropic: a model is required — one adapter wraps exactly one model")
	}
	a := &Adapter{
		apiKey:    cfg.APIKey,
		baseURL:   strings.TrimSuffix(cfg.BaseURL, "/"),
		model:     cfg.Model,
		version:   cfg.Version,
		maxTokens: cfg.MaxTokens,
		client:    cfg.HTTPClient,
	}
	if a.baseURL == "" {
		a.baseURL = defaultBaseURL
	}
	if a.version == "" {
		a.version = defaultVersion
	}
	if a.maxTokens <= 0 {
		a.maxTokens = defaultMaxTokens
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
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.baseURL+"/v1/messages", bytes.NewReader(body))
	if err != nil {
		return wire.Final{}, fmt.Errorf("anthropic: build request: %w: %w", err, &wire.StreamError{Code: wire.ErrCodeBadRequest})
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("X-Api-Key", a.apiKey)
	req.Header.Set("Anthropic-Version", a.version)

	resp, err := a.client.Do(req)
	if err != nil {
		return wire.Final{}, fmt.Errorf("anthropic: call: %w: %w", err, &wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode/100 != 2 {
		return wire.Final{}, statusError(resp)
	}
	return consume(resp.Body, emit)
}

// messagesRequest is the provider's request shape. System messages do not
// travel as messages here — the API takes them as one top-level field.
type messagesRequest struct {
	Model       string         `json:"model"`
	MaxTokens   int            `json:"max_tokens"`
	Stream      bool           `json:"stream"`
	System      string         `json:"system,omitempty"`
	Temperature *float64       `json:"temperature,omitempty"`
	Messages    []messageParam `json:"messages"`
}

type messageParam struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// request translates one transcript. The mapping is deliberately flat: no
// merging of adjacent turns, no reordering, no attribution folded into text
// — Participant is data the record keeps, and writing it into the prompt
// would make it prompting [O: the provider has no attribution field].
func (a *Adapter) request(t wire.Transcript) ([]byte, error) {
	req := messagesRequest{Model: a.model, MaxTokens: a.maxTokens, Stream: true}
	var system []string
	for _, m := range t.Messages {
		switch m.Role {
		case "system":
			if m.Text != "" {
				system = append(system, m.Text)
			}
		case "assistant":
			req.Messages = append(req.Messages, messageParam{Role: "assistant", Content: m.Text})
		default:
			// An unrecognised role is the caller's word for "someone said
			// this"; user is the only role that carries it without claiming
			// the model itself said it.
			req.Messages = append(req.Messages, messageParam{Role: "user", Content: m.Text})
		}
	}
	if len(req.Messages) == 0 {
		return nil, fmt.Errorf("anthropic: a transcript of system messages alone has nothing to answer: %w",
			&wire.StreamError{Code: wire.ErrCodeBadRequest})
	}
	req.System = strings.Join(system, "\n\n")

	// Params are provider request properties; the plane forwarded them
	// uninterpreted and this is where they land.
	if n, ok := numberParam(t.Params, "max_tokens"); ok && n > 0 {
		req.MaxTokens = int(n)
	}
	if temp, ok := numberParam(t.Params, "temperature"); ok {
		// Passed through as given. Current provider models refuse a
		// non-default temperature with a 400 — the parameter belongs to the
		// caller's model choice, so the adapter forwards rather than filters.
		req.Temperature = &temp
	}
	// params["effort"] has no provider mapping yet [O]. It is not a thinking
	// budget: budget_tokens is refused on current models, and effort's
	// provider home is output_config.effort with its own level vocabulary
	// (low|medium|high|xhigh|max). Deciding which of the plane's words means
	// which level is a naming decision, not a translation, so effort is
	// dropped silently until it is made.
	return json.Marshal(req)
}

// numberParam reads a numeric parameter. A decoded body lands every JSON
// number in a float64, but a transcript assembled in-process carries Go's
// own numeric types, so both are read.
func numberParam(p wire.Params, name string) (float64, bool) {
	switch v := p[name].(type) {
	case float64:
		return v, true
	case float32:
		return float64(v), true
	case int:
		return float64(v), true
	case int64:
		return float64(v), true
	case json.Number:
		f, err := v.Float64()
		return f, err == nil
	}
	return 0, false
}

// streamEvent is the provider's SSE payload, read across every event type it
// sends: the discriminator lives in the payload, so the `event:` lines carry
// nothing the data does not.
type streamEvent struct {
	Type  string `json:"type"`
	Delta struct {
		Type       string `json:"type"`
		Text       string `json:"text"`
		StopReason string `json:"stop_reason"`
	} `json:"delta"`
	Usage struct {
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
	Message struct {
		Usage struct {
			OutputTokens int `json:"output_tokens"`
		} `json:"usage"`
	} `json:"message"`
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

var dataPrefix = []byte("data:")

// consume reads the provider's event stream, emitting each text delta as it
// arrives. A stream that ends without message_stop fails even when the read
// itself succeeded: short text reported complete is the one outcome this
// plane refuses, and only the provider's own terminator proves it was not.
func consume(body io.Reader, emit func(chunk []byte) error) (wire.Final, error) {
	var final wire.Final
	emitted := 0
	stopped := false

	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if !bytes.HasPrefix(line, dataPrefix) {
			continue
		}
		var ev streamEvent
		if err := json.Unmarshal(bytes.TrimSpace(line[len(dataPrefix):]), &ev); err != nil {
			return final, fmt.Errorf("anthropic: undecodable stream event: %w: %w", err,
				&wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
		}
		switch ev.Type {
		case "message_start":
			final.UsageOut = ev.Message.Usage.OutputTokens
		case "content_block_delta":
			// Only text deltas are output. Thinking and tool deltas carry
			// nothing the grammar frames as content.
			if ev.Delta.Type != "text_delta" || ev.Delta.Text == "" {
				continue
			}
			if err := emit([]byte(ev.Delta.Text)); err != nil {
				return final, err
			}
			emitted++
		case "message_delta":
			if ev.Delta.StopReason != "" {
				final.StopReason = stopReason(ev.Delta.StopReason)
			}
			if ev.Usage.OutputTokens > 0 {
				final.UsageOut = ev.Usage.OutputTokens
			}
		case "error":
			return final, fmt.Errorf("anthropic: stream error %q: %s: %w", ev.Error.Type, ev.Error.Message,
				&wire.StreamError{Code: eventErrorCode(ev.Error.Type)})
		case "message_stop":
			stopped = true
		}
	}
	if err := sc.Err(); err != nil {
		return final, fmt.Errorf("anthropic: stream broke after %d chunks: %w: %w", emitted, err,
			&wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
	}
	if !stopped {
		return final, fmt.Errorf("anthropic: stream ended after %d chunks without message_stop: %w", emitted,
			&wire.StreamError{Code: wire.ErrCodeBackendUnavailable})
	}
	return final, nil
}

// stopReason maps the provider's vocabulary onto the grammar's. Two words
// have grammar equivalents; everything else — refusal, tool_use, pause_turn,
// model_context_window_exceeded — travels verbatim, because a caller that
// can act on one should read the provider's own word rather than a lossy
// translation into a vocabulary that has none.
func stopReason(provider string) string {
	switch provider {
	case "end_turn":
		return wire.StopEnd
	case "max_tokens":
		return wire.StopMaxTokens
	}
	return provider
}

// statusError maps a non-2xx answer. The provider's own message rides along
// — for a person reading an instance's logs, "invalid x-api-key" is the
// whole diagnosis and the code alone is not.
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
	// 529 (overloaded) and every other non-2xx land on backend_unavailable:
	// from the plane's side they are all "this instance could not serve it".
	return fmt.Errorf("anthropic: provider answered %d: %s: %w", resp.StatusCode, bytes.TrimSpace(detail),
		&wire.StreamError{Code: code})
}

// eventErrorCode maps an error event's type — the mid-stream counterpart of
// a status code, and the shape an overloaded provider takes once the
// response headers are already out.
func eventErrorCode(providerType string) string {
	switch providerType {
	case "authentication_error", "permission_error":
		return ErrCodeProviderAuth
	case "rate_limit_error":
		return ErrCodeProviderRateLimited
	}
	return wire.ErrCodeBackendUnavailable
}
