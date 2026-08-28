//go:build live

package door_test

import (
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// The real-harness arm of acceptance criterion 3 (design 0001 §8.3),
// gated behind the `live` build tag because CI has no harness — a
// person's machine does: `make test-live`. The graduation research
// measured this arm at 2.21s round trips; this test keeps it honest as
// the door evolves.
func TestDoorLiveHarness(t *testing.T) {
	if os.Getenv("SOULSTREAM_INFERENCE_LIVE") == "" {
		t.Fatal("run through `make test-live` — the gate is deliberate, not skipped")
	}
	if _, err := exec.LookPath("claude"); err != nil {
		t.Fatalf("the live arm needs the real harness on PATH: %v", err)
	}
	_, srv := startPlane(t)

	cmd := exec.Command("claude", "-p", "Reply with exactly what you are given")
	cmd.Env = append(os.Environ(),
		"ANTHROPIC_BASE_URL="+srv.URL,
		"ANTHROPIC_API_KEY="+realmKey,
	)
	out, err := runWithTimeout(cmd, 90*time.Second)
	if err != nil {
		t.Fatalf("harness run: %v\noutput: %s", err, out)
	}
	if !strings.Contains(out, "DOOR-MARK-91") {
		t.Fatalf("the harness's answer does not carry the plane's text: %q", out)
	}
}

func runWithTimeout(cmd *exec.Cmd, timeout time.Duration) (string, error) {
	var buf strings.Builder
	cmd.Stdout = &buf
	cmd.Stderr = &buf
	if err := cmd.Start(); err != nil {
		return "", err
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		return buf.String(), err
	case <-time.After(timeout):
		_ = cmd.Process.Kill()
		<-done
		return buf.String(), os.ErrDeadlineExceeded
	}
}
