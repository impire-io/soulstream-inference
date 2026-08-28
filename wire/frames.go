package wire

import (
	"errors"
	"strconv"

	"github.com/nats-io/nats.go"
)

// Frame builders. The invariants the client relies on are enforced here, at
// the only place frames are made: a terminator has no payload parameter, so
// it cannot carry one; a content frame refuses to exist empty and is never
// given a status header.

var errEmptyContent = errors.New("wire: content frame needs a non-empty payload")

// ContentFrame builds a numbered content frame. seq counts from 1, strictly
// consecutively.
func ContentFrame(inbox string, seq int, data []byte) (*nats.Msg, error) {
	if len(data) == 0 {
		return nil, errEmptyContent
	}
	if seq < 1 {
		return nil, errors.New("wire: content frame sequence starts at 1")
	}
	msg := nats.NewMsg(inbox)
	msg.Data = data
	msg.Header.Set(HeaderSeq, strconv.Itoa(seq))
	return msg, nil
}

// DoneTerminator closes a stream. lastSeq names the final content frame, so
// a caller that lost one can tell — the gap check. The Final rides whole:
// stop reason and usage both directions.
func DoneTerminator(inbox string, lastSeq int, f Final, model string) *nats.Msg {
	msg := nats.NewMsg(inbox)
	msg.Header.Set(HeaderStatus, StatusDone)
	msg.Header.Set(HeaderSeq, strconv.Itoa(lastSeq))
	msg.Header.Set(HeaderStopReason, f.StopReason)
	msg.Header.Set(HeaderUsageOut, strconv.Itoa(f.UsageOut))
	msg.Header.Set(HeaderUsageIn, strconv.Itoa(f.UsageIn))
	if model != "" {
		msg.Header.Set(HeaderModel, model)
	}
	return msg
}

// ErrorTerminator abandons a stream. Nothing follows it; partial output
// already delivered stands with the caller, marked incomplete — and
// metered: the Final beside the error carries whatever the generation
// cost before it broke, because standing output that went unmetered would
// undercount exactly the runs that need accounting most.
func ErrorTerminator(inbox string, lastSeq int, code string, f Final) *nats.Msg {
	msg := nats.NewMsg(inbox)
	msg.Header.Set(HeaderStatus, StatusError)
	msg.Header.Set(HeaderSeq, strconv.Itoa(lastSeq))
	msg.Header.Set(HeaderErrorCode, code)
	msg.Header.Set(HeaderUsageOut, strconv.Itoa(f.UsageOut))
	msg.Header.Set(HeaderUsageIn, strconv.Itoa(f.UsageIn))
	return msg
}

// ProgressFrame is a control frame that is not a terminator: no status, so
// the stream continues past it. Long jobs keep the wait honest with it.
func ProgressFrame(inbox, note string) *nats.Msg {
	msg := nats.NewMsg(inbox)
	msg.Header.Set(HeaderProgress, note)
	return msg
}

// OneShotReply answers in a single message: the whole body, the outcome
// headers, and deliberately no sequence number — that absence is what tells
// the caller no terminator is coming.
func OneShotReply(inbox string, data []byte, f Final, model string) (*nats.Msg, error) {
	if len(data) == 0 {
		return nil, errEmptyContent
	}
	msg := nats.NewMsg(inbox)
	msg.Data = data
	msg.Header.Set(HeaderStopReason, f.StopReason)
	msg.Header.Set(HeaderUsageOut, strconv.Itoa(f.UsageOut))
	msg.Header.Set(HeaderUsageIn, strconv.Itoa(f.UsageIn))
	if model != "" {
		msg.Header.Set(HeaderModel, model)
	}
	return msg, nil
}

// MaxFrameBody is the largest content-frame body deliverable under
// maxPayload for the given sequence number. The server charges body plus
// the serialized header block ("NATS/1.0\r\nInfer-Seq: <n>\r\n\r\n") and
// not the subject [measured byte-exactly in the graduation spikes] — and
// the budget shrinks by one byte each time the sequence gains a digit, so
// it is computed per frame, never hardcoded.
func MaxFrameBody(maxPayload int64, seq int) int {
	overhead := len("NATS/1.0\r\n") + len(HeaderSeq) + len(": \r\n") + len(strconv.Itoa(seq)) + len("\r\n")
	n := int(maxPayload) - overhead
	if n < 0 {
		return 0
	}
	return n
}

// Fits reports whether a built message's body plus its serialized header
// block stays under maxPayload — the exact charge the server applies
// (subject and reply are not counted). Used to decide whether a one-shot
// reply fits or must stream instead.
func Fits(msg *nats.Msg, maxPayload int64) bool {
	size := len(msg.Data)
	if len(msg.Header) > 0 {
		size += len("NATS/1.0\r\n") + len("\r\n")
		for k, vs := range msg.Header {
			for _, v := range vs {
				size += len(k) + len(": ") + len(v) + len("\r\n")
			}
		}
	}
	return int64(size) <= maxPayload
}
