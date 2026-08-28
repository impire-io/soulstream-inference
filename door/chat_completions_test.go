package door_test

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/impire-io/soulstream-inference/adapter/standin"
	"github.com/impire-io/soulstream-inference/door"
	"github.com/impire-io/soulstream-inference/wire"
)

// The Chat Completions surface's hermetic arms: the dialect's own auth
// header, the one-shot object, the SSE stream and its [DONE], and the model
// list. The plane behind them is the same plane the Messages surface talks
// to — that is the point of the second surface.

// recorder is an adapter that keeps what the plane was actually given, so a
// translation the door performs can be asserted on the far side of the wire.
type recorder struct {
	mu   sync.Mutex
	last wire.Transcript
	stop string
}

func (r *recorder) Model() string { return "recorder-model" }

func (r *recorder) Generate(_ context.Context, t wire.Transcript, emit func([]byte) error) (wire.Final, error) {
	r.mu.Lock()
	r.last = t
	stop := r.stop
	r.mu.Unlock()
	if err := emit([]byte("recorded")); err != nil {
		return wire.Final{}, err
	}
	if stop == "" {
		stop = wire.StopEnd
	}
	return wire.Final{StopReason: stop, UsageOut: 5}, nil
}

func (r *recorder) transcript(t *testing.T) wire.Transcript {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.last
}

func postChat(t *testing.T, srv *httptest.Server, key, body string) *http.Response {
	t.Helper()
	auth := ""
	if key != "" {
		auth = "Bearer " + key
	}
	return postChatRaw(t, srv, auth, body)
}

func postChatRaw(t *testing.T, srv *httptest.Server, authorization, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	if authorization != "" {
		req.Header.Set("Authorization", authorization)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = resp.Body.Close() })
	return resp
}

// dataLines reads an SSE body as this dialect writes it: bare `data:` lines,
// no event names anywhere.
func dataLines(t *testing.T, resp *http.Response) []string {
	t.Helper()
	var out []string
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			continue
		}
		if !strings.HasPrefix(line, "data: ") {
			t.Fatalf("a non-data line reached the client: %q", line)
		}
		out = append(out, strings.TrimPrefix(line, "data: "))
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return out
}

// The dialect's clients send a bearer token, so that is the header this
// surface reads. A request without one dies before the plane hears of it.
func TestChatCompletionsAuth(t *testing.T) {
	var mu sync.Mutex
	routed := 0
	_, srv := startPlaneWith(t, standin.New("door-model"), func(d *door.Door) {
		d.Route = func(string) (string, error) {
			mu.Lock()
			routed++
			mu.Unlock()
			return "SOULSTREAM.SVC.infer-chat", nil
		}
	})
	const body = `{"model":"m","messages":[{"role":"user","content":"hi"}]}`

	for _, tc := range []struct {
		name, authorization string
	}{
		{"absent", ""},
		{"wrong key", "Bearer wrong-key"},
		{"bare key, no scheme", realmKey},
		{"the other dialect's header value", "X-Api-Key " + realmKey},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp := postChatRaw(t, srv, tc.authorization, body)
			if resp.StatusCode != http.StatusUnauthorized {
				t.Fatalf("got %d, want 401", resp.StatusCode)
			}
		})
	}
	mu.Lock()
	if routed != 0 {
		mu.Unlock()
		t.Fatalf("a refused request reached the plane %d times", routed)
	}
	mu.Unlock()

	if resp := postChat(t, srv, realmKey, body); resp.StatusCode != http.StatusOK {
		t.Fatalf("the realm key was refused: %d", resp.StatusCode)
	}
	// Case is the scheme's business, not the key's.
	if resp := postChatRaw(t, srv, "bearer "+realmKey, body); resp.StatusCode != http.StatusOK {
		t.Fatalf("a lowercase scheme was refused: %d", resp.StatusCode)
	}
}

// The one-shot object, in the shape a client of this dialect decodes.
func TestChatCompletionsOneShot(t *testing.T) {
	_, srv := startPlane(t)
	resp := postChat(t, srv, realmKey,
		`{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":[{"type":"text","text":"hi "},{"type":"text","text":"there"}]}]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("one-shot: %d", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
		t.Fatalf("content type %q", ct)
	}
	var out struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Created int64  `json:"created"`
		Choices []struct {
			Index   int `json:"index"`
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if out.Object != "chat.completion" || out.Model != "m" || out.Created == 0 {
		t.Fatalf("envelope %+v", out)
	}
	if len(out.Choices) != 1 {
		t.Fatalf("%d choices, want 1", len(out.Choices))
	}
	c := out.Choices[0]
	if c.Message.Role != "assistant" || !strings.Contains(c.Message.Content, "DOOR-MARK-91") {
		t.Fatalf("choice %+v", c)
	}
	if c.FinishReason != "stop" {
		t.Fatalf("finish_reason %q, want stop", c.FinishReason)
	}
	// The stand-in reports what it was given: two messages travelled, so
	// both content parts and the system turn made the trip.
	if !strings.Contains(c.Message.Content, "seen=2") {
		t.Fatalf("the plane saw the wrong context: %q", c.Message.Content)
	}
	if out.Usage.CompletionTokens == 0 || out.Usage.TotalTokens != out.Usage.PromptTokens+out.Usage.CompletionTokens {
		t.Fatalf("usage %+v", out.Usage)
	}
}

// The stream: a role delta first, the content, a finish chunk, then the
// marker that ends it. A stream without [DONE] is a truncated stream to
// every client of this dialect, so the door must not omit it.
func TestChatCompletionsStream(t *testing.T) {
	_, srv := startPlane(t)
	resp := postChat(t, srv, realmKey,
		`{"model":"m","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("sse: %d", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("sse content type: %q", ct)
	}
	lines := dataLines(t, resp)
	if len(lines) < 5 {
		t.Fatalf("stream carried %d data lines: %q", len(lines), lines)
	}
	if last := lines[len(lines)-1]; last != "[DONE]" {
		t.Fatalf("the stream ends with %q, want [DONE]", last)
	}

	type chunk struct {
		Object  string `json:"object"`
		Choices []struct {
			Delta struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"delta"`
			FinishReason *string `json:"finish_reason"`
		} `json:"choices"`
		Usage *struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	var text strings.Builder
	sawRole, sawUsage := false, false
	finish := ""
	for i, line := range lines[:len(lines)-1] {
		var c chunk
		if err := json.Unmarshal([]byte(line), &c); err != nil {
			t.Fatalf("chunk %d does not decode: %v (%q)", i, err, line)
		}
		if c.Object != "chat.completion.chunk" {
			t.Fatalf("chunk %d object %q", i, c.Object)
		}
		if c.Usage != nil {
			sawUsage = c.Usage.CompletionTokens > 0
			continue
		}
		if len(c.Choices) != 1 {
			t.Fatalf("chunk %d carries %d choices", i, len(c.Choices))
		}
		if c.Choices[0].Delta.Role != "" {
			if i != 0 {
				t.Fatalf("the role delta arrived at chunk %d, want first", i)
			}
			sawRole = true
		}
		text.WriteString(c.Choices[0].Delta.Content)
		if fr := c.Choices[0].FinishReason; fr != nil {
			finish = *fr
		}
	}
	if !sawRole {
		t.Fatal("no role delta opened the stream")
	}
	if !strings.Contains(text.String(), "DOOR-MARK-91") {
		t.Fatalf("the stream did not carry the plane's text: %q", text.String())
	}
	if finish != "stop" {
		t.Fatalf("finish_reason %q, want stop", finish)
	}
	if !sawUsage {
		t.Fatal("include_usage was asked for and no usage chunk arrived")
	}
}

// Usage is not volunteered: a client that did not ask for it gets the plain
// stream this dialect defines.
func TestChatCompletionsStreamUsageOnlyWhenAsked(t *testing.T) {
	_, srv := startPlane(t)
	resp := postChat(t, srv, realmKey, `{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	for _, line := range dataLines(t, resp) {
		if strings.Contains(line, `"usage"`) {
			t.Fatalf("an unasked usage chunk arrived: %q", line)
		}
	}
}

// The door's stop reason is the inverse of the adapter's translation, not a
// constant: a generation cut off at the token cap must not read "stop".
func TestChatCompletionsFinishReasonFollowsThePlane(t *testing.T) {
	for _, tc := range []struct{ plane, want string }{
		{wire.StopEnd, "stop"},
		{wire.StopMaxTokens, "length"},
		{"refusal", "refusal"},
	} {
		t.Run(tc.plane, func(t *testing.T) {
			_, srv := startPlaneWith(t, &recorder{stop: tc.plane}, nil)
			resp := postChat(t, srv, realmKey, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
			var out struct {
				Choices []struct {
					FinishReason string `json:"finish_reason"`
				} `json:"choices"`
			}
			if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
				t.Fatal(err)
			}
			if len(out.Choices) != 1 || out.Choices[0].FinishReason != tc.want {
				t.Fatalf("finish_reason %+v, want %q", out.Choices, tc.want)
			}
		})
	}
}

// developer is this dialect's rename of system; the transcript knows only
// the older word, so the door translates rather than letting an instruction
// arrive as something someone merely said.
func TestChatCompletionsRoleTranslation(t *testing.T) {
	rec := &recorder{}
	_, srv := startPlaneWith(t, rec, nil)
	postChat(t, srv, realmKey, `{"model":"m","messages":[
		{"role":"developer","content":"be brief"},
		{"role":"user","content":"hi"},
		{"role":"assistant","content":"hello"},
		{"role":"tool","content":"42"}]}`)

	got := rec.transcript(t)
	want := []wire.Message{
		{Role: "system", Text: "be brief"},
		{Role: "user", Text: "hi"},
		{Role: "assistant", Text: "hello"},
		{Role: "tool", Text: "42"},
	}
	if len(got.Messages) != len(want) {
		t.Fatalf("%d messages reached the plane, want %d: %+v", len(got.Messages), len(want), got.Messages)
	}
	for i, w := range want {
		if got.Messages[i] != w {
			t.Fatalf("message %d is %+v, want %+v", i, got.Messages[i], w)
		}
	}
}

// A body that does not decode is refused in this dialect's own error shape.
func TestChatCompletionsBadBody(t *testing.T) {
	_, srv := startPlane(t)
	resp := postChat(t, srv, realmKey, `not json`)
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("got %d, want 400", resp.StatusCode)
	}
	var out struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if out.Error.Type != "invalid_request_error" || out.Error.Message == "" {
		t.Fatalf("error body %+v", out)
	}
}

// An empty message list has nothing to answer and never reaches the plane.
func TestChatCompletionsNoMessages(t *testing.T) {
	_, srv := startPlane(t)
	resp := postChat(t, srv, realmKey, `{"model":"m","messages":[]}`)
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("got %d, want 400", resp.StatusCode)
	}
}

// The model list: names when the catalogue supplies them, a valid empty list
// when it does not, and a realm key either way.
func TestModelsList(t *testing.T) {
	get := func(srv *httptest.Server, key string) *http.Response {
		t.Helper()
		req, err := http.NewRequest(http.MethodGet, srv.URL+"/v1/models", nil)
		if err != nil {
			t.Fatal(err)
		}
		if key != "" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = resp.Body.Close() })
		return resp
	}
	decode := func(resp *http.Response) struct {
		Object string `json:"object"`
		Data   []struct {
			ID      string `json:"id"`
			Object  string `json:"object"`
			OwnedBy string `json:"owned_by"`
		} `json:"data"`
	} {
		t.Helper()
		var out struct {
			Object string `json:"object"`
			Data   []struct {
				ID      string `json:"id"`
				Object  string `json:"object"`
				OwnedBy string `json:"owned_by"`
			} `json:"data"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatal(err)
		}
		return out
	}

	t.Run("hook absent", func(t *testing.T) {
		_, srv := startPlane(t)
		resp := get(srv, realmKey)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("got %d, want 200", resp.StatusCode)
		}
		out := decode(resp)
		if out.Object != "list" {
			t.Fatalf("object %q, want list", out.Object)
		}
		// Decoded length is the same for [] and null; the raw shape is what
		// separates a door with nothing to list from one a client cannot read.
		if len(out.Data) != 0 {
			t.Fatalf("data %+v, want empty", out.Data)
		}
	})

	t.Run("hook absent writes an empty array, not null", func(t *testing.T) {
		_, srv := startPlane(t)
		resp := get(srv, realmKey)
		var raw map[string]json.RawMessage
		if err := json.NewDecoder(resp.Body).Decode(&raw); err != nil {
			t.Fatal(err)
		}
		if string(raw["data"]) != "[]" {
			t.Fatalf(`data is %s, want []`, raw["data"])
		}
	})

	t.Run("hook present", func(t *testing.T) {
		_, srv := startPlaneWith(t, standin.New("door-model"), func(d *door.Door) {
			d.Models = func() []string { return []string{"realm-fast", "realm-deep"} }
		})
		out := decode(get(srv, realmKey))
		if len(out.Data) != 2 {
			t.Fatalf("data %+v, want two entries", out.Data)
		}
		for i, want := range []string{"realm-fast", "realm-deep"} {
			if out.Data[i].ID != want || out.Data[i].Object != "model" || out.Data[i].OwnedBy == "" {
				t.Fatalf("entry %d is %+v, want id %q", i, out.Data[i], want)
			}
		}
	})

	t.Run("keyless", func(t *testing.T) {
		_, srv := startPlane(t)
		if resp := get(srv, ""); resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("got %d, want 401 — the catalogue is realm information", resp.StatusCode)
		}
	})
}
