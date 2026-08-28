package openai_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/nats-io/nats-server/v2/server"
	"github.com/nats-io/nats.go"

	"github.com/impire-io/soulstream-inference/adapter/openai"
	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/instance"
	"github.com/impire-io/soulstream-inference/wire"
)

// The Chat Completions stream, spoken by a local server. Every gate in this
// file is hermetic: no key, no network, no provider.

const doneMarker = "[DONE]"

func contentChunk(text string) string {
	return fmt.Sprintf(`{"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":%q},"finish_reason":null}]}`, text)
}

func roleChunk() string {
	return `{"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`
}

func finishChunk(reason string) string {
	return fmt.Sprintf(`{"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":%q}]}`, reason)
}

// usageChunk is what stream_options.include_usage buys: a last chunk with no
// choices at all.
func usageChunk(completion int) string {
	return fmt.Sprintf(`{"id":"c1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":%d,"total_tokens":%d}}`, completion, completion+9)
}

// stub is the server's endpoint: it records what was asked and plays back
// whatever the test scripts.
type stub struct {
	mu      sync.Mutex
	bodies  []map[string]any
	headers []http.Header
	url     string
}

func newStub(t *testing.T, handle http.HandlerFunc) *stub {
	t.Helper()
	s := &stub{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("provider called at %q, want /v1/chat/completions", r.URL.Path)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("request body does not decode: %v", err)
		}
		s.mu.Lock()
		s.bodies = append(s.bodies, body)
		s.headers = append(s.headers, r.Header.Clone())
		s.mu.Unlock()
		handle(w, r)
	}))
	t.Cleanup(srv.Close)
	s.url = srv.URL
	return s
}

func (s *stub) lastBody(t *testing.T) map[string]any {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.bodies) == 0 {
		t.Fatal("the provider was never called")
	}
	return s.bodies[len(s.bodies)-1]
}

func (s *stub) lastHeaders(t *testing.T) http.Header {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.headers) == 0 {
		t.Fatal("the provider was never called")
	}
	return s.headers[len(s.headers)-1]
}

// stream writes the scripted events, flushing each so the adapter sees them
// as they are produced rather than as one body. This dialect carries no
// `event:` lines — every frame is a bare data line.
func stream(w http.ResponseWriter, events ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	fl, _ := w.(http.Flusher)
	for _, ev := range events {
		_, _ = fmt.Fprintf(w, "data: %s\n\n", ev)
		if fl != nil {
			fl.Flush()
		}
	}
}

func newAdapter(t *testing.T, url string, mod func(*openai.Config)) *openai.Adapter {
	t.Helper()
	cfg := openai.Config{APIKey: "sk-test", BaseURL: url, Model: "test-model"}
	if mod != nil {
		mod(&cfg)
	}
	a, err := openai.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// collector records what reached the caller, in order.
type collector struct {
	chunks []string
	fail   error
}

func (c *collector) emit(chunk []byte) error {
	if c.fail != nil {
		return c.fail
	}
	c.chunks = append(c.chunks, string(chunk))
	return nil
}

func oneUser(text string) wire.Transcript {
	return wire.Transcript{Messages: []wire.Message{{Role: "user", Text: text}}}
}

func streamErrorCode(t *testing.T, err error) string {
	t.Helper()
	var se *wire.StreamError
	if !errors.As(err, &se) {
		t.Fatalf("error carries no *wire.StreamError: %v", err)
	}
	return se.Code
}

// The dialect is many servers, so configuration decides which: a key alone
// means the public API, a base URL alone means a local runtime, and neither
// is a half-configured adapter that could only ever fail.
func TestNewRefusesHalfConfiguration(t *testing.T) {
	if _, err := openai.New(openai.Config{APIKey: "k", Model: "m"}); err != nil {
		t.Fatalf("a keyed adapter on the default URL was refused: %v", err)
	}
	if _, err := openai.New(openai.Config{BaseURL: "http://127.0.0.1:11434", Model: "m"}); err != nil {
		t.Fatalf("a keyless local runtime was refused: %v", err)
	}
	if _, err := openai.New(openai.Config{Model: "m"}); err == nil {
		t.Fatal("a keyless adapter on the public API was accepted — it can only fail")
	}
	if _, err := openai.New(openai.Config{APIKey: "k", BaseURL: "http://x"}); err == nil {
		t.Fatal("a modelless adapter was accepted")
	}
}

// A keyless adapter sends no Authorization header at all: an invented bearer
// token is a lie a local runtime has to reject.
func TestKeylessSendsNoAuthorization(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, roleChunk(), contentChunk("ok"), finishChunk("stop"), doneMarker)
	})
	a, err := openai.New(openai.Config{BaseURL: s.url, Model: "local-model"})
	if err != nil {
		t.Fatal(err)
	}
	var got collector
	if _, err := a.Generate(t.Context(), oneUser("hi"), got.emit); err != nil {
		t.Fatal(err)
	}
	if v := s.lastHeaders(t).Get("Authorization"); v != "" {
		t.Fatalf("a keyless adapter sent Authorization: %q", v)
	}
}

// A configured key travels as a bearer token — this dialect's header, not
// the Messages API's.
func TestKeyTravelsAsBearer(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("ok"), finishChunk("stop"), doneMarker)
	})
	var got collector
	if _, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit); err != nil {
		t.Fatal(err)
	}
	if want, got := "Bearer sk-test", s.lastHeaders(t).Get("Authorization"); got != want {
		t.Fatalf("Authorization %q, want %q", got, want)
	}
}

// The happy path: deltas reach the caller in order, and the outcome the
// terminator will carry comes back with the last events.
func TestStreamingHappyPath(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, roleChunk(),
			contentChunk("Hel"), contentChunk("lo, "), contentChunk("plane"),
			finishChunk("stop"), usageChunk(42), doneMarker)
	})
	var got collector
	final, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"Hel", "lo, ", "plane"}; !equal(got.chunks, want) {
		t.Fatalf("chunks %q, want %q in that order", got.chunks, want)
	}
	if final.StopReason != wire.StopEnd || final.UsageOut != 42 {
		t.Fatalf("final %+v, want stop %q usage 42", final, wire.StopEnd)
	}
	body := s.lastBody(t)
	if body["stream"] != true {
		t.Fatalf("the request did not ask for a stream: %v", body["stream"])
	}
	opts, _ := body["stream_options"].(map[string]any)
	if opts == nil || opts["include_usage"] != true {
		t.Fatalf("stream_options %v, want include_usage true — usage has no other source here", body["stream_options"])
	}
}

// A server that never learned stream_options still answers; usage is simply
// unknown, and the generation is not failed over it.
func TestUsageAbsentTolerated(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("ok"), finishChunk("stop"), doneMarker)
	})
	var got collector
	final, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
	if err != nil {
		t.Fatal(err)
	}
	if final.UsageOut != 0 || final.StopReason != wire.StopEnd {
		t.Fatalf("final %+v, want usage 0 with the stop reason intact", final)
	}
}

// Two finish reasons have grammar words; the rest travel verbatim.
func TestFinishReasonMapping(t *testing.T) {
	for _, tc := range []struct{ provider, want string }{
		{"stop", wire.StopEnd},
		{"length", wire.StopMaxTokens},
		{"content_filter", "content_filter"},
		{"tool_calls", "tool_calls"},
	} {
		t.Run(tc.provider, func(t *testing.T) {
			s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
				stream(w, contentChunk("x"), finishChunk(tc.provider), usageChunk(7), doneMarker)
			})
			var got collector
			final, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
			if err != nil {
				t.Fatal(err)
			}
			if final.StopReason != tc.want {
				t.Fatalf("stop reason %q, want %q", final.StopReason, tc.want)
			}
		})
	}
}

// A refused call is a refused call: the code names which refusal, and
// nothing reached the caller.
func TestStatusMapping(t *testing.T) {
	for _, tc := range []struct {
		status int
		want   string
	}{
		{http.StatusUnauthorized, openai.ErrCodeProviderAuth},
		{http.StatusForbidden, openai.ErrCodeProviderAuth},
		{http.StatusTooManyRequests, openai.ErrCodeProviderRateLimited},
		{http.StatusBadRequest, wire.ErrCodeBadRequest},
		{http.StatusInternalServerError, wire.ErrCodeBackendUnavailable},
		{http.StatusServiceUnavailable, wire.ErrCodeBackendUnavailable},
	} {
		t.Run(fmt.Sprint(tc.status), func(t *testing.T) {
			s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(`{"error":{"message":"provider said no","type":"x"}}`))
			})
			var got collector
			_, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
			if code := streamErrorCode(t, err); code != tc.want {
				t.Fatalf("code %q, want %q", code, tc.want)
			}
			if len(got.chunks) != 0 {
				t.Fatalf("a refused call emitted %d chunks", len(got.chunks))
			}
			if !strings.Contains(err.Error(), "provider said no") {
				t.Fatalf("the provider's own message was dropped: %v", err)
			}
		})
	}
}

// An overloaded server that already sent headers says so mid-stream. The
// dialect's servers disagree about which field carries the meaning, so both
// are read.
func TestMidStreamErrorEvent(t *testing.T) {
	for _, tc := range []struct {
		name, event, want string
	}{
		{"typed", `{"error":{"type":"rate_limit_error","message":"slow down"}}`, openai.ErrCodeProviderRateLimited},
		{"coded", `{"error":{"type":"invalid_request_error","code":"invalid_api_key","message":"slow down"}}`, openai.ErrCodeProviderAuth},
		{"neither", `{"error":{"type":"server_error","message":"slow down"}}`, wire.ErrCodeBackendUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
				stream(w, contentChunk("partial"), tc.event)
			})
			var got collector
			_, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
			if code := streamErrorCode(t, err); code != tc.want {
				t.Fatalf("code %q, want %q", code, tc.want)
			}
			if !equal(got.chunks, []string{"partial"}) {
				t.Fatalf("chunks %q — output emitted before the error must stand", got.chunks)
			}
		})
	}
}

// The disconnect arm: the connection dies after two deltas. The error is
// returned so the instance can frame an error terminator, and the two chunks
// already emitted stand — nothing was buffered waiting for the end.
func TestMidStreamDisconnect(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("one"), contentChunk("two"))
		panic(http.ErrAbortHandler)
	})
	var got collector
	_, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
	if err == nil {
		t.Fatal("a truncated stream reported success")
	}
	if code := streamErrorCode(t, err); code != wire.ErrCodeBackendUnavailable {
		t.Fatalf("code %q, want %q", code, wire.ErrCodeBackendUnavailable)
	}
	// A broken read, not a tidy end: the two failures must stay distinct.
	if !strings.Contains(err.Error(), "stream broke") {
		t.Fatalf("a disconnect reported as something else: %v", err)
	}
	if !equal(got.chunks, []string{"one", "two"}) {
		t.Fatalf("chunks %q, want both delivered before the break", got.chunks)
	}
}

// A stream that ends cleanly, with a finish_reason and even a usage chunk,
// but without [DONE] is the failure this grammar exists to refuse: short
// text that would otherwise read complete. The finish_reason is not the
// terminal marker — only [DONE] is.
func TestSilentTruncationRefused(t *testing.T) {
	for _, tc := range []struct {
		name   string
		events []string
	}{
		{"mid-answer", []string{contentChunk("half an ans")}},
		{"after finish_reason", []string{contentChunk("all of it"), finishChunk("stop"), usageChunk(4)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
				stream(w, tc.events...)
			})
			var got collector
			_, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
			if err == nil {
				t.Fatal("a stream without [DONE] reported success")
			}
			if code := streamErrorCode(t, err); code != wire.ErrCodeBackendUnavailable {
				t.Fatalf("code %q, want %q", code, wire.ErrCodeBackendUnavailable)
			}
			if !strings.Contains(err.Error(), "without [DONE]") {
				t.Fatalf("the missing terminator was not what was reported: %v", err)
			}
		})
	}
}

// An emit failure abandons the generation with the emitter's own error.
func TestEmitFailureAbandons(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("x"), finishChunk("stop"), doneMarker)
	})
	sentinel := errors.New("inbox gone")
	got := collector{fail: sentinel}
	if _, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit); !errors.Is(err, sentinel) {
		t.Fatalf("emit failure returned %v, want the emitter's error", err)
	}
}

// Translation: system messages stay messages and keep their position — this
// dialect has no top-level system field — roles map, an unknown role lands
// as user, and params reach the request.
func TestTranscriptAndParamsTranslation(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("ok"), finishChunk("stop"), usageChunk(3), doneMarker)
	})
	transcript := wire.Transcript{
		Messages: []wire.Message{
			{Role: "system", Text: "first rule"},
			{Role: "user", Text: "question", Participant: "daan"},
			{Role: "assistant", Text: "answer"},
			{Role: "system", Text: "second rule"},
			{Role: "system", Text: ""},
			{Role: "narrator", Text: "an unknown role"},
		},
		Params: wire.Params{"max_tokens": float64(77), "temperature": 0.25, "effort": "high"},
	}
	var got collector
	if _, err := newAdapter(t, s.url, nil).Generate(t.Context(), transcript, got.emit); err != nil {
		t.Fatal(err)
	}

	body := s.lastBody(t)
	if _, present := body["system"]; present {
		t.Fatal("a top-level system field was sent — this dialect has none")
	}
	if body["max_tokens"] != float64(77) {
		t.Fatalf("max_tokens %v, want the param's 77 to override the config", body["max_tokens"])
	}
	if body["temperature"] != 0.25 {
		t.Fatalf("temperature %v, want 0.25 passed through", body["temperature"])
	}
	for _, name := range []string{"effort", "reasoning_effort"} {
		if _, present := body[name]; present {
			t.Fatalf("%s reached the provider — its mapping is an open question, not a field", name)
		}
	}
	msgs, _ := body["messages"].([]any)
	want := []struct{ role, content string }{
		{"system", "first rule"},
		{"user", "question"},
		{"assistant", "answer"},
		{"system", "second rule"},
		{"user", "an unknown role"},
	}
	if len(msgs) != len(want) {
		t.Fatalf("%d messages, want %d (the empty system message left the list, the rest kept their order)", len(msgs), len(want))
	}
	for i, w := range want {
		m, _ := msgs[i].(map[string]any)
		if m["role"] != w.role || m["content"] != w.content {
			t.Fatalf("message %d is %v, want role %q content %q", i, m, w.role, w.content)
		}
	}
}

// A configured MaxTokens is what travels when the transcript says nothing —
// and an unset one travels as nothing at all, leaving the server's own
// default rather than a cap invented here.
func TestConfiguredMaxTokensTravels(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("ok"), finishChunk("stop"), doneMarker)
	})
	var got collector
	a := newAdapter(t, s.url, func(c *openai.Config) { c.MaxTokens = 128 })
	if _, err := a.Generate(t.Context(), oneUser("hi"), got.emit); err != nil {
		t.Fatal(err)
	}
	if body := s.lastBody(t); body["max_tokens"] != float64(128) {
		t.Fatalf("max_tokens %v, want 128", body["max_tokens"])
	}
	if _, present := s.lastBody(t)["temperature"]; present {
		t.Fatal("an unset temperature was sent anyway")
	}

	if _, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit); err != nil {
		t.Fatal(err)
	}
	if _, present := s.lastBody(t)["max_tokens"]; present {
		t.Fatal("an unset max_tokens was sent anyway — the server's default is not this adapter's to overrule")
	}
}

// A transcript with nothing to answer is refused here rather than at the
// provider's expense.
func TestEmptyTranscriptRefused(t *testing.T) {
	s := newStub(t, func(_ http.ResponseWriter, _ *http.Request) {
		t.Error("the provider was called for a transcript with no messages")
	})
	var got collector
	_, err := newAdapter(t, s.url, nil).Generate(t.Context(),
		wire.Transcript{Messages: []wire.Message{{Role: "system", Text: ""}}}, got.emit)
	if code := streamErrorCode(t, err); code != wire.ErrCodeBadRequest {
		t.Fatalf("code %q, want %q", code, wire.ErrCodeBadRequest)
	}
}

// A cancelled context ends the generation.
func TestContextCancellation(t *testing.T) {
	release := make(chan struct{})
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("one"))
		<-release
	})
	t.Cleanup(func() { close(release) })

	ctx, cancel := context.WithCancel(t.Context())
	var got collector
	done := make(chan error, 1)
	go func() {
		_, err := newAdapter(t, s.url, nil).Generate(ctx, oneUser("hi"), func(chunk []byte) error {
			err := got.emit(chunk)
			cancel()
			return err
		})
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("a cancelled generation reported success")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("a cancelled generation did not end")
	}
}

// The composition arm: this adapter under a real instance, answering a real
// client through the plane, in both reply shapes.
func TestThroughInstanceAndCollect(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, roleChunk(),
			contentChunk("PONG"), contentChunk(" from"), contentChunk(" the provider"),
			finishChunk("stop"), usageChunk(11), doneMarker)
	})
	url := startServer(t)
	in, err := instance.Serve(connect(t, url), instance.Config{Capability: "chat"},
		newAdapter(t, s.url, func(c *openai.Config) { c.Model = "provider-model" }))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Stop() })

	body, err := wire.EncodeTranscript(oneUser("ping"))
	if err != nil {
		t.Fatal(err)
	}
	caller := connect(t, url)
	for _, streamed := range []bool{true, false} {
		res, err := client.Collect(caller, client.AnycastSubject("chat"), body, streamed, 10*time.Second)
		if err != nil {
			t.Fatalf("streamed=%v: %v", streamed, err)
		}
		if res.Text != "PONG from the provider" || !res.Complete {
			t.Fatalf("streamed=%v: %+v", streamed, res)
		}
		if res.StopReason != wire.StopEnd || res.UsageOut != 11 || res.Model != "provider-model" {
			t.Fatalf("streamed=%v: outcome %+v", streamed, res)
		}
		if streamed && res.Frames != 3 {
			t.Fatalf("streamed reply arrived in %d frames, want one per delta", res.Frames)
		}
	}
}

// A provider refusal reaches the caller as an error terminal with the
// adapter's own code — wire never learned the word, and it travels anyway.
func TestProviderRefusalReachesCaller(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"message":"incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}`))
	})
	url := startServer(t)
	in, err := instance.Serve(connect(t, url), instance.Config{Capability: "chat"}, newAdapter(t, s.url, nil))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Stop() })

	body, err := wire.EncodeTranscript(oneUser("ping"))
	if err != nil {
		t.Fatal(err)
	}
	res, err := client.Collect(connect(t, url), client.AnycastSubject("chat"), body, true, 10*time.Second)
	if code := streamErrorCode(t, err); code != openai.ErrCodeProviderAuth {
		t.Fatalf("code %q, want %q", code, openai.ErrCodeProviderAuth)
	}
	if res.Complete {
		t.Fatal("a refused generation reported complete")
	}
}

// A truncated stream reaches the caller as an error terminal with the
// partial output standing — the adapter duty proved end to end.
func TestTruncationReachesCallerWithPartialStanding(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, contentChunk("half an ans"))
	})
	url := startServer(t)
	in, err := instance.Serve(connect(t, url), instance.Config{Capability: "chat"}, newAdapter(t, s.url, nil))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Stop() })

	body, err := wire.EncodeTranscript(oneUser("ping"))
	if err != nil {
		t.Fatal(err)
	}
	res, err := client.Collect(connect(t, url), client.AnycastSubject("chat"), body, true, 10*time.Second)
	if code := streamErrorCode(t, err); code != wire.ErrCodeBackendUnavailable {
		t.Fatalf("code %q, want %q", code, wire.ErrCodeBackendUnavailable)
	}
	if res.Complete {
		t.Fatal("a truncated generation reported complete")
	}
	if res.Text != "half an ans" {
		t.Fatalf("partial output %q, want the emitted chunk to stand", res.Text)
	}
}

func startServer(t *testing.T) string {
	t.Helper()
	ns, err := server.NewServer(&server.Options{Host: "127.0.0.1", Port: -1, NoLog: true, NoSigs: true})
	if err != nil {
		t.Fatal(err)
	}
	go ns.Start()
	if !ns.ReadyForConnections(10 * time.Second) {
		ns.Shutdown()
		t.Fatal("server not ready")
	}
	t.Cleanup(ns.Shutdown)
	return ns.ClientURL()
}

func connect(t *testing.T, url string) *nats.Conn {
	t.Helper()
	nc, err := nats.Connect(url)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(nc.Close)
	return nc
}

func equal(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}
