package anthropic_test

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

	"github.com/impire-io/soulstream-inference/adapter/anthropic"
	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/instance"
	"github.com/impire-io/soulstream-inference/wire"
)

// The provider's stream, spoken by a local server. Every gate in this file
// is hermetic: no key, no network, no provider.

const (
	messageStart = `{"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":9,"output_tokens":1}}}`
	messageStop  = `{"type":"message_stop"}`
)

func textDelta(text string) string {
	return fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":%q}}`, text)
}

func messageDelta(stop string, usageOut int) string {
	return fmt.Sprintf(`{"type":"message_delta","delta":{"stop_reason":%q,"stop_sequence":null},"usage":{"output_tokens":%d}}`, stop, usageOut)
}

// stub is the provider's endpoint: it records what was asked and plays back
// whatever the test scripts.
type stub struct {
	mu     sync.Mutex
	bodies []map[string]any
	url    string
}

func newStub(t *testing.T, handle http.HandlerFunc) *stub {
	t.Helper()
	s := &stub{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/messages" {
			t.Errorf("provider called at %q, want /v1/messages", r.URL.Path)
		}
		if got := r.Header.Get("X-Api-Key"); got == "" {
			t.Error("request carried no X-Api-Key")
		}
		if got := r.Header.Get("Anthropic-Version"); got == "" {
			t.Error("request carried no Anthropic-Version")
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("request body does not decode: %v", err)
		}
		s.mu.Lock()
		s.bodies = append(s.bodies, body)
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

// stream writes the scripted events, flushing each so the adapter sees them
// as they are produced rather than as one body.
func stream(w http.ResponseWriter, events ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	fl, _ := w.(http.Flusher)
	for _, ev := range events {
		var typed struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal([]byte(ev), &typed)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", typed.Type, ev)
		if fl != nil {
			fl.Flush()
		}
	}
}

func newAdapter(t *testing.T, url string, mod func(*anthropic.Config)) *anthropic.Adapter {
	t.Helper()
	cfg := anthropic.Config{APIKey: "sk-test", BaseURL: url, Model: "test-model"}
	if mod != nil {
		mod(&cfg)
	}
	a, err := anthropic.New(cfg)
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

// A half-configured provider is refused, not defaulted into existence.
func TestNewRefusesHalfConfiguration(t *testing.T) {
	if _, err := anthropic.New(anthropic.Config{Model: "m"}); err == nil {
		t.Fatal("a keyless provider was accepted")
	}
	if _, err := anthropic.New(anthropic.Config{APIKey: "k"}); err == nil {
		t.Fatal("a modelless provider was accepted")
	}
}

// The happy path: deltas reach the caller in order, and the outcome the
// terminator will carry comes back with the last event.
func TestStreamingHappyPath(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart,
			textDelta("Hel"), textDelta("lo, "), textDelta("plane"),
			messageDelta("end_turn", 42), messageStop)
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
	if body := s.lastBody(t); body["stream"] != true {
		t.Fatalf("the request did not ask for a stream: %v", body["stream"])
	}
}

// Two provider stop reasons have grammar words; the rest travel verbatim.
func TestStopReasonMapping(t *testing.T) {
	for _, tc := range []struct{ provider, want string }{
		{"end_turn", wire.StopEnd},
		{"max_tokens", wire.StopMaxTokens},
		{"refusal", "refusal"},
		{"tool_use", "tool_use"},
	} {
		t.Run(tc.provider, func(t *testing.T) {
			s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
				stream(w, messageStart, textDelta("x"), messageDelta(tc.provider, 7), messageStop)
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
		{http.StatusUnauthorized, anthropic.ErrCodeProviderAuth},
		{http.StatusForbidden, anthropic.ErrCodeProviderAuth},
		{http.StatusTooManyRequests, anthropic.ErrCodeProviderRateLimited},
		{529, wire.ErrCodeBackendUnavailable},
		{http.StatusInternalServerError, wire.ErrCodeBackendUnavailable},
	} {
		t.Run(fmt.Sprint(tc.status), func(t *testing.T) {
			s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(`{"type":"error","error":{"type":"x","message":"provider said no"}}`))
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

// An overloaded provider that already sent headers says so mid-stream.
func TestMidStreamErrorEvent(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart, textDelta("partial"),
			`{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}`)
	})
	var got collector
	_, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
	if code := streamErrorCode(t, err); code != wire.ErrCodeBackendUnavailable {
		t.Fatalf("code %q, want %q", code, wire.ErrCodeBackendUnavailable)
	}
	if !equal(got.chunks, []string{"partial"}) {
		t.Fatalf("chunks %q — output emitted before the error must stand", got.chunks)
	}
}

// The disconnect arm: the connection dies after two deltas. The error is
// returned so the instance can frame an error terminator, and the two chunks
// already emitted stand — nothing was buffered waiting for the end.
func TestMidStreamDisconnect(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart, textDelta("one"), textDelta("two"))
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

// A stream that ends cleanly but without message_stop is the failure this
// grammar exists to refuse: short text that would otherwise read complete.
func TestSilentTruncationRefused(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart, textDelta("half an ans"))
	})
	var got collector
	_, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit)
	if err == nil {
		t.Fatal("a stream without message_stop reported success")
	}
	if code := streamErrorCode(t, err); code != wire.ErrCodeBackendUnavailable {
		t.Fatalf("code %q, want %q", code, wire.ErrCodeBackendUnavailable)
	}
	if !strings.Contains(err.Error(), "without message_stop") {
		t.Fatalf("the missing terminator was not what was reported: %v", err)
	}
}

// An emit failure abandons the generation with the emitter's own error.
func TestEmitFailureAbandons(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart, textDelta("x"), messageDelta("end_turn", 1), messageStop)
	})
	sentinel := errors.New("inbox gone")
	got := collector{fail: sentinel}
	if _, err := newAdapter(t, s.url, nil).Generate(t.Context(), oneUser("hi"), got.emit); !errors.Is(err, sentinel) {
		t.Fatalf("emit failure returned %v, want the emitter's error", err)
	}
}

// Translation: system messages concatenate into the one system field, roles
// map, an unknown role lands as user, and params reach the request.
func TestTranscriptAndParamsTranslation(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart, textDelta("ok"), messageDelta("end_turn", 3), messageStop)
	})
	transcript := wire.Transcript{
		Messages: []wire.Message{
			{Role: "system", Text: "first rule"},
			{Role: "user", Text: "question", Participant: "daan"},
			{Role: "assistant", Text: "answer"},
			{Role: "system", Text: "second rule"},
			{Role: "narrator", Text: "an unknown role"},
		},
		Params: wire.Params{"max_tokens": float64(77), "temperature": 0.25, "effort": "high"},
	}
	var got collector
	if _, err := newAdapter(t, s.url, nil).Generate(t.Context(), transcript, got.emit); err != nil {
		t.Fatal(err)
	}

	body := s.lastBody(t)
	if want := "first rule\n\nsecond rule"; body["system"] != want {
		t.Fatalf("system %q, want %q", body["system"], want)
	}
	if body["max_tokens"] != float64(77) {
		t.Fatalf("max_tokens %v, want the param's 77 to override the config", body["max_tokens"])
	}
	if body["temperature"] != 0.25 {
		t.Fatalf("temperature %v, want 0.25 passed through", body["temperature"])
	}
	if _, present := body["effort"]; present {
		t.Fatal("effort reached the provider — its mapping is an open question, not a field")
	}
	msgs, _ := body["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("%d messages, want 3 (the two system messages left the list)", len(msgs))
	}
	want := []struct{ role, content string }{
		{"user", "question"},
		{"assistant", "answer"},
		{"user", "an unknown role"},
	}
	for i, w := range want {
		m, _ := msgs[i].(map[string]any)
		if m["role"] != w.role || m["content"] != w.content {
			t.Fatalf("message %d is %v, want role %q content %q", i, m, w.role, w.content)
		}
	}
}

// A configured MaxTokens is what travels when the transcript says nothing.
func TestConfiguredMaxTokensTravels(t *testing.T) {
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart, textDelta("ok"), messageDelta("end_turn", 1), messageStop)
	})
	a := newAdapter(t, s.url, func(c *anthropic.Config) { c.MaxTokens = 128 })
	var got collector
	if _, err := a.Generate(t.Context(), oneUser("hi"), got.emit); err != nil {
		t.Fatal(err)
	}
	if body := s.lastBody(t); body["max_tokens"] != float64(128) {
		t.Fatalf("max_tokens %v, want 128", body["max_tokens"])
	}
	if _, present := s.lastBody(t)["temperature"]; present {
		t.Fatal("an unset temperature was sent anyway")
	}
}

// A transcript with nothing to answer is refused here rather than at the
// provider's expense.
func TestSystemOnlyTranscriptRefused(t *testing.T) {
	s := newStub(t, func(_ http.ResponseWriter, _ *http.Request) {
		t.Error("the provider was called for a transcript with no messages")
	})
	var got collector
	_, err := newAdapter(t, s.url, nil).Generate(t.Context(),
		wire.Transcript{Messages: []wire.Message{{Role: "system", Text: "only a rule"}}}, got.emit)
	if code := streamErrorCode(t, err); code != wire.ErrCodeBadRequest {
		t.Fatalf("code %q, want %q", code, wire.ErrCodeBadRequest)
	}
}

// A cancelled context ends the generation.
func TestContextCancellation(t *testing.T) {
	release := make(chan struct{})
	s := newStub(t, func(w http.ResponseWriter, _ *http.Request) {
		stream(w, messageStart, textDelta("one"))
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
		stream(w, messageStart,
			textDelta("PONG"), textDelta(" from"), textDelta(" the provider"),
			messageDelta("end_turn", 11), messageStop)
	})
	url := startServer(t)
	in, err := instance.Serve(connect(t, url), instance.Config{Capability: "chat"},
		newAdapter(t, s.url, func(c *anthropic.Config) { c.Model = "provider-model" }))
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
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}`))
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
	if code := streamErrorCode(t, err); code != anthropic.ErrCodeProviderAuth {
		t.Fatalf("code %q, want %q", code, anthropic.ErrCodeProviderAuth)
	}
	if res.Complete {
		t.Fatal("a refused generation reported complete")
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
