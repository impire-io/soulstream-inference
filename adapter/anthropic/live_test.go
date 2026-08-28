//go:build live

package anthropic_test

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/impire-io/soulstream-inference/adapter/anthropic"
	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/instance"
	"github.com/impire-io/soulstream-inference/wire"
)

// The provider arm of design 0001 §4: a real credential, a real model, one
// answer through the plane. Gated behind the `live` build tag because CI has
// no key — a person's machine does: `make test-live-anthropic`. It fails
// rather than skips when the gate is not met, so a green run always means
// the provider actually answered.
func TestAnthropicLiveProvider(t *testing.T) {
	if os.Getenv("SOULSTREAM_INFERENCE_LIVE") == "" {
		t.Fatal("run through `make test-live-anthropic` — the gate is deliberate, not skipped")
	}
	key := os.Getenv("ANTHROPIC_API_KEY")
	if key == "" {
		t.Fatal("the provider arm needs ANTHROPIC_API_KEY in the environment; the deployment custodies it, the adapter never reads a store")
	}

	adapter, err := anthropic.New(anthropic.Config{
		APIKey:    key,
		Model:     "claude-haiku-4-5-20251001",
		MaxTokens: 64,
	})
	if err != nil {
		t.Fatal(err)
	}

	url := startServer(t)
	in, err := instance.Serve(connect(t, url), instance.Config{Capability: "chat"}, adapter)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Stop() })

	body, err := wire.EncodeTranscript(wire.Transcript{Messages: []wire.Message{
		{Role: "user", Text: "Reply with exactly: PONG"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	res, err := client.Collect(connect(t, url), client.AnycastSubject("chat"), body, true, 60*time.Second)
	if err != nil {
		t.Fatalf("live generation: %v (partial %q)", err, res.Text)
	}
	if !res.Complete || strings.TrimSpace(res.Text) == "" {
		t.Fatalf("live generation returned nothing usable: %+v", res)
	}
	if res.StopReason != wire.StopEnd {
		t.Fatalf("stop reason %q, want %q", res.StopReason, wire.StopEnd)
	}
	t.Logf("provider answered %q in %d frames, %d output tokens", res.Text, res.Frames, res.UsageOut)
}
