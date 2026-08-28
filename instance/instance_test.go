package instance_test

import (
	"errors"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/nats-io/nats-server/v2/server"
	"github.com/nats-io/nats.go"
	"github.com/nats-io/nats.go/jetstream"

	"github.com/impire-io/soulstream-inference/adapter/standin"
	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/instance"
	"github.com/impire-io/soulstream-inference/wire"
)

func startServer(t *testing.T, opts func(*server.Options)) string {
	t.Helper()
	o := &server.Options{Host: "127.0.0.1", Port: -1, NoLog: true, NoSigs: true, JetStream: true, StoreDir: t.TempDir()}
	if opts != nil {
		opts(o)
	}
	ns, err := server.NewServer(o)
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

func serveStandin(t *testing.T, url, model string, mod func(*standin.Adapter)) *instance.Instance {
	t.Helper()
	ad := standin.New(model)
	if mod != nil {
		mod(ad)
	}
	in, err := instance.Serve(connect(t, url), instance.Config{Capability: "chat", Tags: "region:test"}, ad)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Stop() })
	return in
}

func oneUserBody(t *testing.T, text string) []byte {
	t.Helper()
	body, err := wire.EncodeTranscript(wire.Transcript{Messages: []wire.Message{{Role: "user", Text: text}}})
	if err != nil {
		t.Fatal(err)
	}
	return body
}

// Acceptance criterion 1 (design 0001 §8.1, the fleet arms): anycast from
// both instances, resolve with metadata, pin to exactly the pinned one, and
// the truthful no-responders answer. The scope arm lives in scope_test.go.
func TestFleetShape(t *testing.T) {
	url := startServer(t, nil)
	serveStandin(t, url, "alpha", nil)
	beta := serveStandin(t, url, "beta", nil)
	caller := connect(t, url)

	served := map[string]int{}
	for range 40 {
		res, err := client.Collect(caller, client.AnycastSubject("chat"), oneUserBody(t, "hi"), false, 3*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		served[res.Model]++
	}
	if served["alpha"] == 0 || served["beta"] == 0 || served["alpha"]+served["beta"] != 40 {
		t.Fatalf("anycast split %v — want both serving, total 40", served)
	}

	instances, err := client.Resolve(caller, 600*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if len(instances) != 2 {
		t.Fatalf("resolve found %d instances, want 2", len(instances))
	}
	var pinned string
	for _, in := range instances {
		if in.Model == "beta" {
			pinned = in.ID
		}
		if in.Tags["region"] != "test" {
			t.Fatalf("instance %s lost its tags: %+v", in.ID, in.Tags)
		}
	}
	if pinned != beta.ID() {
		t.Fatalf("resolve pinned %q, want %q", pinned, beta.ID())
	}
	for range 10 {
		res, err := client.Collect(caller, client.UnicastSubject("chat", pinned), oneUserBody(t, "hi"), false, 3*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		if res.Model != "beta" {
			t.Fatalf("unicast served by %q, want beta", res.Model)
		}
	}

	_, err = client.Collect(caller, client.AnycastSubject("embed"), oneUserBody(t, "hi"), false, 2*time.Second)
	if err != nats.ErrNoResponders {
		t.Fatalf("unserved capability: got %v, want ErrNoResponders", err)
	}
}

// Acceptance criterion 2 (§8.2): the four reply shapes through the one
// Collect loop; the error terminal with partial output standing.
func TestReplyShapesThroughOneLoop(t *testing.T) {
	url := startServer(t, nil)
	caller := connect(t, url)

	// Streamed: the adapter chunks; frames arrive in order.
	serveStandin(t, url, "streamer", func(a *standin.Adapter) { a.Answer = strings.Repeat("s", 100); a.ChunkSize = 30 })
	res, err := client.Collect(caller, client.AnycastSubject("chat"), oneUserBody(t, "go"), true, 3*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Complete || res.Frames < 2 || !strings.Contains(res.Text, "model=streamer") {
		t.Fatalf("streamed arm: %+v", res)
	}
}

func TestOneShotAndOversized(t *testing.T) {
	// A tiny max_payload makes "oversized" cheap to manufacture.
	url := startServer(t, func(o *server.Options) { o.MaxPayload = 512 })
	caller := connect(t, url)
	serveStandin(t, url, "brief", nil)

	res, err := client.Collect(caller, client.AnycastSubject("chat"), oneUserBody(t, "hi"), false, 3*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Complete || res.Frames != 1 {
		t.Fatalf("one-shot arm: %+v", res)
	}

	// The same request against a result that cannot fit: it streams, the
	// caller's code path unchanged.
	url2 := startServer(t, func(o *server.Options) { o.MaxPayload = 256 })
	caller2 := connect(t, url2)
	serveStandin(t, url2, "verbose", func(a *standin.Adapter) { a.Answer = strings.Repeat("v", 600) })
	res, err = client.Collect(caller2, client.AnycastSubject("chat"), oneUserBody(t, "hi"), false, 3*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Complete || res.Frames < 2 || len(res.Text) < 600 {
		t.Fatalf("oversized one-shot arm: frames=%d len=%d", res.Frames, len(res.Text))
	}
}

func TestErrorIsTerminal(t *testing.T) {
	url := startServer(t, nil)
	caller := connect(t, url)
	serveStandin(t, url, "failing", func(a *standin.Adapter) { a.Fail = wire.ErrCodeBackendUnavailable })

	res, err := client.Collect(caller, client.AnycastSubject("chat"), oneUserBody(t, "hi"), true, 3*time.Second)
	se := &wire.StreamError{}
	if !asStreamError(err, &se) || se.Code != wire.ErrCodeBackendUnavailable {
		t.Fatalf("want a StreamError with the adapter's code, got %v", err)
	}
	if res.Complete {
		t.Fatal("an errored generation reported complete")
	}
}

func asStreamError(err error, target **wire.StreamError) bool {
	return errors.As(err, target)
}

// Acceptance criterion 5 (§8.5): the record stays the only record. Context
// arrives complete each request (the stand-in reports how many messages it
// saw), a replaced instance changes nothing, and the census finds no
// stream, KV, or bucket the plane created.
func TestStatelessAndCensusClean(t *testing.T) {
	url := startServer(t, nil)
	caller := connect(t, url)
	first := serveStandin(t, url, "gamma", nil)

	// The caller assembles growing context — standing in for the record's
	// materialisation — and the instance's report proves it traveled.
	var context []wire.Message
	round := func(text string, wantSeen int) {
		t.Helper()
		context = append(context, wire.Message{Role: "user", Text: text})
		body, err := wire.EncodeTranscript(wire.Transcript{Messages: context})
		if err != nil {
			t.Fatal(err)
		}
		res, err := client.Collect(caller, client.AnycastSubject("chat"), body, false, 3*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		want := "seen=" + strconv.Itoa(wantSeen)
		if !strings.Contains(res.Text, want) {
			t.Fatalf("round: got %q, want %s", res.Text, want)
		}
		context = append(context, wire.Message{Role: "assistant", Text: res.Text})
	}
	round("one", 1)
	round("two", 3)

	// Replace the instance mid-conversation: nothing it held mattered.
	if err := first.Stop(); err != nil {
		t.Fatal(err)
	}
	serveStandin(t, url, "delta", nil)
	round("three", 5)

	// The census: the plane created nothing durable.
	js, err := jetstream.New(caller)
	if err != nil {
		t.Fatal(err)
	}
	names := js.StreamNames(t.Context())
	for name := range names.Name() {
		t.Fatalf("census: the plane created stream %q", name)
	}
	if names.Err() != nil {
		t.Fatal(names.Err())
	}
}
