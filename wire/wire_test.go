package wire

import (
	"strings"
	"testing"

	"github.com/nats-io/nats.go"
)

// The invariants are enforced at construction — a frame that would break
// the grammar cannot be built.
func TestFrameInvariants(t *testing.T) {
	if _, err := ContentFrame("inbox", 1, nil); err == nil {
		t.Fatal("an empty content frame was built")
	}
	if _, err := ContentFrame("inbox", 0, []byte("x")); err == nil {
		t.Fatal("a zero-sequence content frame was built")
	}
	if _, err := OneShotReply("inbox", nil, Final{StopReason: StopEnd}, "m"); err == nil {
		t.Fatal("an empty one-shot reply was built")
	}

	done := DoneTerminator("inbox", 3, Final{StopReason: StopEnd, UsageOut: 7, UsageIn: 4}, "m")
	if len(done.Data) != 0 {
		t.Fatal("a terminator carries payload")
	}
	if HeaderInt(done.Header, HeaderUsageIn) != 4 {
		t.Fatal("the terminator must meter input too")
	}
	errT := ErrorTerminator("inbox", 2, ErrCodeBackendUnavailable, Final{UsageOut: 7, UsageIn: 3})
	if len(errT.Data) != 0 || errT.Header.Get(HeaderStatus) != StatusError {
		t.Fatal("error terminator malformed")
	}
	if HeaderInt(errT.Header, HeaderUsageOut) != 7 || HeaderInt(errT.Header, HeaderUsageIn) != 3 {
		t.Fatal("an error terminator must meter the run that broke, both directions")
	}
	prog := ProgressFrame("inbox", "still working")
	if len(prog.Data) != 0 || prog.Header.Get(HeaderStatus) != "" {
		t.Fatal("a progress frame must be empty and status-less")
	}
	content, err := ContentFrame("inbox", 1, []byte("x"))
	if err != nil {
		t.Fatal(err)
	}
	if content.Header.Get(HeaderStatus) != "" {
		t.Fatal("a content frame carries status")
	}
}

// The per-frame budget shrinks as the sequence gains digits — computed,
// never hardcoded [the graduation spike measured the overhead byte-exact].
func TestMaxFrameBodyShrinksWithSequenceDigits(t *testing.T) {
	const maxPayload = 1024
	at9 := MaxFrameBody(maxPayload, 9)
	at10 := MaxFrameBody(maxPayload, 10)
	if at10 != at9-1 {
		t.Fatalf("budget at seq 10 = %d, want one byte under seq 9's %d", at10, at9)
	}
	if at9 <= 0 || at9 >= maxPayload {
		t.Fatalf("budget %d out of range", at9)
	}
}

// Fits charges body plus the serialized header block, nothing else.
func TestFitsChargesHeaders(t *testing.T) {
	msg := nats.NewMsg("subject.is.not.charged.no.matter.how.long.it.gets")
	msg.Data = []byte(strings.Repeat("x", 1000))
	msg.Header = nats.Header{}
	msg.Header.Set(HeaderSeq, "1")
	overhead := len("NATS/1.0\r\n") + len(HeaderSeq) + len(": ") + 1 + len("\r\n") + len("\r\n")
	if !Fits(msg, int64(1000+overhead)) {
		t.Fatal("exact fit refused")
	}
	if Fits(msg, int64(1000+overhead-1)) {
		t.Fatal("one byte over accepted")
	}
}

func TestTranscriptCodec(t *testing.T) {
	body, err := EncodeTranscript(Transcript{
		Messages: []Message{{Role: "user", Text: "hello"}},
		Params:   Params{"effort": "low"},
	})
	if err != nil {
		t.Fatal(err)
	}
	back, err := DecodeBody(body)
	if err != nil {
		t.Fatal(err)
	}
	if len(back.Messages) != 1 || back.EffortOf() != "low" {
		t.Fatalf("round trip lost content: %+v", back)
	}

	raw, err := DecodeBody([]byte("plain text becomes one user message"))
	if err != nil {
		t.Fatal(err)
	}
	if len(raw.Messages) != 1 || raw.Messages[0].Role != "user" {
		t.Fatalf("raw body: %+v", raw)
	}

	if _, err := DecodeBody([]byte(`{"params":{}}`)); err == nil {
		t.Fatal("a JSON body with no messages was accepted")
	}
	if _, err := DecodeBody(nil); err == nil {
		t.Fatal("an empty body was accepted")
	}
	if _, err := EncodeTranscript(Transcript{}); err == nil {
		t.Fatal("an empty transcript encoded")
	}
}
