// Package standin is the adapter every hermetic gate runs against: a
// deterministic "model" that streams a scripted answer and reports what it
// was given — how many context messages arrived, what effort was asked —
// so tests can prove context traveled and parameters landed without a
// provider anywhere near the suite.
package standin

import (
	"context"
	"fmt"
	"strings"

	"github.com/impire-io/soulstream-inference/wire"
)

// Adapter is the stand-in. Zero value is unusable; use New.
type Adapter struct {
	model string
	// Answer is the scripted reply; empty means the report line alone.
	Answer string
	// ChunkSize cuts the reply into that many bytes per emitted chunk;
	// zero emits it whole.
	ChunkSize int
	// Fail, when set, abandons every generation with this error code
	// after emitting nothing — the mid-stream error arm belongs to tests
	// that emit first and then set it.
	Fail string
}

// New wraps the named stand-in model.
func New(model string) *Adapter { return &Adapter{model: model} }

// Model names what this adapter wraps.
func (a *Adapter) Model() string { return a.model }

// Generate reports and answers deterministically.
func (a *Adapter) Generate(_ context.Context, t wire.Transcript, emit func([]byte) error) (wire.Final, error) {
	if a.Fail != "" {
		return wire.Final{}, &wire.StreamError{Code: a.Fail}
	}
	report := fmt.Sprintf("model=%s seen=%d effort=%s", a.model, len(t.Messages), t.EffortOf())
	out := report
	if a.Answer != "" {
		out = report + "\n" + a.Answer
	}
	// The stand-in meters deterministically: input is the context's
	// message count, output the reply's word count — numbers a test can
	// predict, which is the whole point of a stand-in.
	final := wire.Final{StopReason: wire.StopEnd,
		UsageOut: len(strings.Fields(out)), UsageIn: len(t.Messages)}
	if a.ChunkSize <= 0 {
		if err := emit([]byte(out)); err != nil {
			return wire.Final{}, err
		}
		return final, nil
	}
	for off := 0; off < len(out); off += a.ChunkSize {
		end := min(off+a.ChunkSize, len(out))
		if err := emit([]byte(out[off:end])); err != nil {
			return wire.Final{}, err
		}
	}
	return final, nil
}
