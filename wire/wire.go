// Package wire is the inference plane's reply grammar and body contract —
// the one vocabulary instances speak and the one loop clients need.
//
// The grammar's whole idea: meaning lives in headers, and an empty payload
// selects the control plane. A message with bytes in it is content; a
// message with no bytes is the instance talking about the stream rather
// than in it. The substrate itself speaks this idiom (heartbeats, flow
// control, 503 no-responders), which is why it composes with nothing added.
//
// Invariants are enforced where frames are made and refused where frames
// are read, as protocol errors — never conventions. The failure mode this
// grammar is designed against is silent truncation: a caller receiving
// short text marked complete. Hence content sequences are strictly
// consecutive, the terminator names the last content sequence as a second
// check, and every empty frame must carry a recognized discriminator.
package wire

import (
	"fmt"
	"strconv"

	"github.com/nats-io/nats.go"
)

// Header names.
const (
	// HeaderStream is set on a request: "true" asks for a streamed reply.
	// It is a wish, not a shape guarantee — a result that outgrows the
	// payload budget streams regardless, and the first frame's sequence
	// number tells the caller which case it got.
	HeaderStream = "Infer-Stream"
	// HeaderSeq numbers content frames strictly consecutively from 1. Its
	// presence on the first reply is how a caller learns it is being
	// streamed to; on a terminator it names the last content frame — the
	// gap check, because inbox delivery is at-most-once.
	HeaderSeq = "Infer-Seq"
	// HeaderStatus appears only on a terminator, and a terminator is
	// always empty-payload. The terminator never smuggles content.
	HeaderStatus = "Infer-Status"
	// HeaderProgress marks an empty-payload control frame that is not a
	// terminator: the stream continues past it.
	HeaderProgress = "Infer-Progress"
	// HeaderStopReason, HeaderUsageOut and HeaderUsageIn carry the
	// outcome — on the terminator of a stream, or on the single message
	// of a one-shot — where middleware can read them without touching a
	// body. Input usage rides too: the door's metering needs a truthful
	// prompt-token source, and the adapters have the number.
	HeaderStopReason = "Infer-Stop-Reason"
	HeaderUsageOut   = "Infer-Usage-Output-Tokens"
	HeaderUsageIn    = "Infer-Usage-Input-Tokens"
	// HeaderErrorCode qualifies an error terminator.
	HeaderErrorCode = "Infer-Error-Code"
	// HeaderModel names the model an instance wraps — informative,
	// response-only; never a request parameter.
	HeaderModel = "Infer-Model"
)

// HeaderStatus values.
const (
	StatusDone  = "done"
	StatusError = "error"
)

// Stop reasons.
const (
	StopEnd       = "end"
	StopMaxTokens = "max_tokens"
	StopCancelled = "cancelled"
)

// Error codes an instance may put on an error terminator.
const (
	ErrCodeBackendUnavailable = "backend_unavailable"
	ErrCodeFormatUnsupported  = "format_unsupported"
	ErrCodeBadRequest         = "bad_request"
)

// Final is what an adapter reports when a generation completes: why it
// stopped and what it cost, both directions. The instance stamps it onto
// the terminator or the one-shot reply, where middleware reads it without
// touching a body — and a Final returned beside an error still meters
// whatever was known when the generation broke.
type Final struct {
	StopReason string
	UsageOut   int
	UsageIn    int
}

// Result is what one call yields, whichever shape the reply took.
type Result struct {
	Text       string
	Frames     int
	Complete   bool
	Status     string
	StopReason string
	UsageOut   int
	UsageIn    int
	Model      string
}

// StreamError reports a stream the instance ended with an error
// terminator. It travels alongside a Result holding the partial output
// already delivered, which stands — marked incomplete, never discarded.
type StreamError struct {
	Code string
}

func (e *StreamError) Error() string { return "inference stream ended with error: " + e.Code }

// ProtocolError reports a reply that broke the grammar.
type ProtocolError struct{ msg string }

func (e *ProtocolError) Error() string { return "inference reply grammar violated: " + e.msg }

// NewProtocolError builds a grammar violation for the reading side.
func NewProtocolError(format string, args ...any) error {
	return &ProtocolError{msg: fmt.Sprintf(format, args...)}
}

// HeaderInt reads a numeric header, zero when absent or malformed.
func HeaderInt(h nats.Header, name string) int {
	n, err := strconv.Atoi(h.Get(name))
	if err != nil {
		return 0
	}
	return n
}
