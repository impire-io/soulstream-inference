package catalogue_test

import (
	"context"
	"testing"
	"time"

	"github.com/nats-io/nats-server/v2/server"
	"github.com/nats-io/nats.go"
	"github.com/nats-io/nats.go/jetstream"

	"github.com/impire-io/soulstream-inference/catalogue"
)

func startServer(t *testing.T) string {
	t.Helper()
	o := &server.Options{Host: "127.0.0.1", Port: -1, NoLog: true, NoSigs: true, JetStream: true, StoreDir: t.TempDir()}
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

func bucket(t *testing.T) jetstream.KeyValue {
	t.Helper()
	nc, err := nats.Connect(startServer(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(nc.Close)
	js, err := jetstream.New(nc)
	if err != nil {
		t.Fatal(err)
	}
	kv, err := js.CreateKeyValue(context.Background(), catalogue.Config())
	if err != nil {
		t.Fatal(err)
	}
	return kv
}

// The wire form is the contract: every hand writes these bytes and no
// other. A change here is a change to what every realm has stored.
func TestTheWireFormIsPinned(t *testing.T) {
	cases := []struct {
		name string
		e    catalogue.Entry
		want string
	}{
		{"anycast", catalogue.Entry{Capability: "chat"}, `{"capability":"chat"}`},
		{"pinned", catalogue.Entry{Capability: "chat", ModelPin: "claude-sonnet-5"}, `{"capability":"chat","model_pin":"claude-sonnet-5"}`},
		{"tagged", catalogue.Entry{Capability: "chat", Tags: map[string]string{"tier": "fast"}}, `{"capability":"chat","tags":{"tier":"fast"}}`},
	}
	for _, c := range cases {
		got, err := c.e.Encode()
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if string(got) != c.want {
			t.Fatalf("%s: encoded %s, the contract says %s", c.name, got, c.want)
		}
		back, err := catalogue.Decode(got)
		if err != nil {
			t.Fatalf("%s: decode: %v", c.name, err)
		}
		if back.Capability != c.e.Capability || back.ModelPin != c.e.ModelPin {
			t.Fatalf("%s: round trip changed the entry: %+v", c.name, back)
		}
	}
}

func TestAnEntryWithoutACapabilityRefuses(t *testing.T) {
	if _, err := (catalogue.Entry{ModelPin: "m"}).Encode(); err == nil {
		t.Fatal("an entry without a capability encoded; the codec must refuse")
	}
}

func TestWhatDoesNotParseRefuses(t *testing.T) {
	if _, err := catalogue.Decode([]byte("not json")); err == nil {
		t.Fatal("garbage decoded; the codec must refuse")
	}
}

func TestTheDescriptorCarriesTheWholeEntry(t *testing.T) {
	e := catalogue.Entry{
		Capability:    "chat",
		ModelPin:      "m",
		Tags:          map[string]string{"a": "b"},
		DefaultParams: map[string]any{"effort": "low"},
	}
	d := e.Descriptor()
	if d.Capability != e.Capability || d.ModelPin != e.ModelPin || d.Tags["a"] != "b" || d.DefaultParams["effort"] != "low" {
		t.Fatalf("the descriptor dropped a field: %+v", d)
	}
}

func TestSetGetListDeleteOnTheBucket(t *testing.T) {
	ctx := context.Background()
	kv := bucket(t)

	if _, found, err := catalogue.Get(ctx, kv, "sonnet"); err != nil || found {
		t.Fatalf("an unwritten name must be an ordinary absence, got found=%v err=%v", found, err)
	}
	if names, err := catalogue.List(ctx, kv); err != nil || len(names) != 0 {
		t.Fatalf("an empty catalogue must list nothing, got %v err=%v", names, err)
	}

	if err := catalogue.Set(ctx, kv, "sonnet", catalogue.Entry{Capability: "chat", ModelPin: "claude-sonnet-5"}); err != nil {
		t.Fatal(err)
	}
	if err := catalogue.Set(ctx, kv, "any", catalogue.Entry{Capability: "chat"}); err != nil {
		t.Fatal(err)
	}

	e, found, err := catalogue.Get(ctx, kv, "sonnet")
	if err != nil || !found {
		t.Fatalf("get after set: found=%v err=%v", found, err)
	}
	if e.ModelPin != "claude-sonnet-5" {
		t.Fatalf("the pin did not survive: %+v", e)
	}

	// Set is re-point: the same name, a new entry, no residue.
	if err := catalogue.Set(ctx, kv, "sonnet", catalogue.Entry{Capability: "chat", ModelPin: "claude-fable-5"}); err != nil {
		t.Fatal(err)
	}
	e, _, _ = catalogue.Get(ctx, kv, "sonnet")
	if e.ModelPin != "claude-fable-5" {
		t.Fatalf("re-point did not move the pin: %+v", e)
	}

	names, err := catalogue.List(ctx, kv)
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 || names[0].Name != "any" || names[1].Name != "sonnet" {
		t.Fatalf("the listing must be every name, sorted: %+v", names)
	}

	if err := catalogue.Delete(ctx, kv, "sonnet"); err != nil {
		t.Fatal(err)
	}
	if _, found, _ := catalogue.Get(ctx, kv, "sonnet"); found {
		t.Fatal("a deleted name still answers")
	}
	if names, _ := catalogue.List(ctx, kv); len(names) != 1 {
		t.Fatalf("the deleted name still lists: %+v", names)
	}
	// Deleting the already-gone is an ordinary success.
	if err := catalogue.Delete(ctx, kv, "sonnet"); err != nil {
		t.Fatal(err)
	}
}

func TestASetThatCannotEncodeWritesNothing(t *testing.T) {
	ctx := context.Background()
	kv := bucket(t)
	if err := catalogue.Set(ctx, kv, "bad", catalogue.Entry{}); err == nil {
		t.Fatal("a capability-less set must refuse")
	}
	if _, found, _ := catalogue.Get(ctx, kv, "bad"); found {
		t.Fatal("the refused set left a key behind")
	}
}
