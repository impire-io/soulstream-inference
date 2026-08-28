package door_test

import (
	"bufio"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/nats-io/nats-server/v2/server"
	"github.com/nats-io/nats.go"

	"github.com/impire-io/soulstream-inference/adapter/standin"
	"github.com/impire-io/soulstream-inference/door"
	"github.com/impire-io/soulstream-inference/instance"
)

const realmKey = "sk-realm-test-key"

func startPlane(t *testing.T) (*nats.Conn, *httptest.Server) {
	t.Helper()
	ad := standin.New("door-model")
	ad.Answer = "DOOR-MARK-91 the answer"
	return startPlaneWith(t, ad, nil)
}

// startPlaneWith raises the same plane behind an adapter of the test's
// choosing and a door the test may configure — the hooks (Route, Models)
// are what the product wiring fills in, so a gate that exercises them has to
// supply them.
func startPlaneWith(t *testing.T, ad instance.Adapter, mod func(*door.Door)) (*nats.Conn, *httptest.Server) {
	t.Helper()
	opts := &server.Options{Host: "127.0.0.1", Port: -1, NoLog: true, NoSigs: true}
	ns, err := server.NewServer(opts)
	if err != nil {
		t.Fatal(err)
	}
	go ns.Start()
	if !ns.ReadyForConnections(10 * time.Second) {
		ns.Shutdown()
		t.Fatal("server not ready")
	}
	t.Cleanup(ns.Shutdown)

	ncInstance, err := nats.Connect(ns.ClientURL())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ncInstance.Close)
	in, err := instance.Serve(ncInstance, instance.Config{Capability: "chat"}, ad)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Stop() })

	ncDoor, err := nats.Connect(ns.ClientURL())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ncDoor.Close)
	d := &door.Door{Conn: ncDoor, Authorize: func(k string) bool { return k == realmKey }}
	if mod != nil {
		mod(d)
	}
	h, err := d.Handler()
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return ncInstance, srv
}

func post(t *testing.T, srv *httptest.Server, key, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	if key != "" {
		req.Header.Set("X-Api-Key", key)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = resp.Body.Close() })
	return resp
}

// Acceptance criterion 3's hermetic arms (design 0001 §8.3): the health
// check, the keyless refusal with zero plane deliveries, the one-shot
// JSON reply, and the SSE stream — all through the plane. The real
// harness arm is TestDoorLiveHarness (build tag `live`).
func TestDoorHermetic(t *testing.T) {
	_, srv := startPlane(t)

	resp, err := http.Head(srv.URL + "/api/hello")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("health: %v %v", resp.StatusCode, err)
	}

	resp = post(t, srv, "", `{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("keyless: got %d, want 401", resp.StatusCode)
	}

	resp = post(t, srv, "wrong-key", `{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("wrong key: got %d, want 401", resp.StatusCode)
	}

	// One-shot JSON.
	resp = post(t, srv, realmKey, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("one-shot: %d", resp.StatusCode)
	}
	var out struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Content) != 1 || !strings.Contains(out.Content[0].Text, "DOOR-MARK-91") {
		t.Fatalf("one-shot answer: %+v", out)
	}

	// SSE: the stream ends with message_stop and carries the plane's text.
	resp = post(t, srv, realmKey, `{"model":"m","stream":true,"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("sse: %d", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("sse content type: %q", ct)
	}
	sawText, sawStop := false, false
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.Contains(line, "DOOR-MARK-91") {
			sawText = true
		}
		if strings.Contains(line, "message_stop") {
			sawStop = true
		}
	}
	if !sawText || !sawStop {
		t.Fatalf("sse stream incomplete: text=%v stop=%v", sawText, sawStop)
	}
}
