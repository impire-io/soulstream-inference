//go:build live

package openai_test

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/impire-io/soulstream-inference/adapter/openai"
	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/instance"
	"github.com/impire-io/soulstream-inference/wire"
)

// The provider arm of design 0001 §4 for the Chat Completions dialect: a
// real server, a real model, one answer through the plane. Gated behind the
// `live` build tag because CI has no key — a person's machine does: `make
// test-live-openai`. It fails rather than skips when the gate is not met, so
// a green run always means the server actually answered.
//
// OPENAI_BASE_URL points the same arm at any server speaking the dialect
// (Ollama, vLLM, LM Studio, llama.cpp); with a base URL set the key may be
// empty, because a local runtime authenticates nobody.
func TestOpenAILiveProvider(t *testing.T) {
	if os.Getenv("SOULSTREAM_INFERENCE_LIVE") == "" {
		t.Fatal("run through `make test-live-openai` — the gate is deliberate, not skipped")
	}
	key := os.Getenv("OPENAI_API_KEY")
	baseURL := os.Getenv("OPENAI_BASE_URL")
	if key == "" && baseURL == "" {
		t.Fatal("the provider arm needs OPENAI_API_KEY in the environment (or OPENAI_BASE_URL for a keyless local runtime); the deployment custodies it, the adapter never reads a store")
	}
	model := os.Getenv("OPENAI_MODEL")
	if model == "" {
		model = "gpt-4o-mini"
	}

	adapter, err := openai.New(openai.Config{
		APIKey:    key,
		BaseURL:   baseURL,
		Model:     model,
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
	t.Logf("%s answered %q in %d frames, %d output tokens", model, res.Text, res.Frames, res.UsageOut)
}
