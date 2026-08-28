// Package client is the caller's side of the inference plane: one collect
// loop for every reply shape, resolution over the micro discovery surface,
// and the virtual-name catalogue descriptor. It contains no router —
// anycast is the queue group, unicast is an instance suffix, and anything
// smarter is a caller's policy over these three primitives.
package client

import (
	"strings"
	"time"

	"github.com/nats-io/nats.go"

	"github.com/impire-io/soulstream-inference/wire"
)

// Collect issues one inference request and consumes whatever reply shape
// comes back. This is the whole client. Every shape — streamed, one-shot,
// a one-shot that outgrew the payload budget and streamed anyway, and a
// stream that failed mid-flight — comes through here unchanged; the
// caller never branches on which one it got.
//
// A plain request cannot serve here: it takes the first reply as the
// answer and tears the inbox down, truncating a multi-frame reply. The
// inbox is therefore ours, subscribed before the request goes out.
//
// On a stream the instance ended with an error terminator, Collect
// returns the partial Result AND a *wire.StreamError: the output already
// delivered stands, marked incomplete.
func Collect(nc *nats.Conn, subject string, body []byte, stream bool, timeout time.Duration) (wire.Result, error) {
	return run(nc, subject, body, stream, timeout, nil)
}

// Stream is Collect with the chunks delivered as they arrive — the seam an
// interactive surface needs: without it a door flattens the plane's whole
// stream into one delta after the answer already exists. onChunk sees every
// content chunk in order (a one-shot reply arrives as one chunk — the
// caller cannot tell and does not need to); an onChunk error abandons the
// consumption. The returned Result still carries the assembled text and
// the outcome, exactly as Collect's would.
func Stream(nc *nats.Conn, subject string, body []byte, timeout time.Duration, onChunk func([]byte) error) (wire.Result, error) {
	return run(nc, subject, body, true, timeout, onChunk)
}

// run is the one loop both entries share; onChunk nil means collect-only.
func run(nc *nats.Conn, subject string, body []byte, stream bool, timeout time.Duration, onChunk func([]byte) error) (wire.Result, error) {
	var res wire.Result

	inbox := nats.NewInbox()
	sub, err := nc.SubscribeSync(inbox)
	if err != nil {
		return res, err
	}
	defer func() { _ = sub.Unsubscribe() }()

	req := nats.NewMsg(subject)
	req.Reply = inbox
	req.Data = body
	if stream {
		req.Header.Set(wire.HeaderStream, "true")
	}
	if err := nc.PublishMsg(req); err != nil {
		return res, err
	}
	if err := nc.Flush(); err != nil {
		return res, err
	}

	deadline := time.Now().Add(timeout)
	var text strings.Builder
	lastSeq := 0
	first := true

	for {
		msg, err := sub.NextMsg(time.Until(deadline))
		if err != nil {
			// A subject nobody serves surfaces here as the library's own
			// typed no-responders error, immediately — the routing layer
			// answering truthfully; it never enters the loop as a frame.
			return res, err
		}

		if len(msg.Data) > 0 {
			seq := msg.Header.Get(wire.HeaderSeq)

			// The one-shot tell: content, first out of the inbox,
			// unnumbered. Correlation is the completion signal — no
			// terminator follows.
			if first && seq == "" {
				if onChunk != nil {
					if err := onChunk(msg.Data); err != nil {
						return res, err
					}
				}
				res.Text = string(msg.Data)
				res.Frames = 1
				res.Complete = true
				res.Status = wire.StatusDone
				res.StopReason = msg.Header.Get(wire.HeaderStopReason)
				res.UsageOut = wire.HeaderInt(msg.Header, wire.HeaderUsageOut)
				res.UsageIn = wire.HeaderInt(msg.Header, wire.HeaderUsageIn)
				res.Model = msg.Header.Get(wire.HeaderModel)
				return res, nil
			}
			first = false

			if seq == "" {
				return res, wire.NewProtocolError("content frame %d carries no %s", lastSeq+1, wire.HeaderSeq)
			}
			if st := msg.Header.Get(wire.HeaderStatus); st != "" {
				return res, wire.NewProtocolError("content frame %s carries %s=%q; status belongs on an empty terminator",
					seq, wire.HeaderStatus, st)
			}
			n := wire.HeaderInt(msg.Header, wire.HeaderSeq)
			if n != lastSeq+1 {
				return res, wire.NewProtocolError("%s jumped to %q after %d — a frame was lost", wire.HeaderSeq, seq, lastSeq)
			}
			lastSeq = n
			if onChunk != nil {
				if err := onChunk(msg.Data); err != nil {
					return res, err
				}
			}
			text.WriteString(string(msg.Data))
			res.Frames = n
			continue
		}

		// Empty payload: the control plane.
		first = false
		status := msg.Header.Get(wire.HeaderStatus)
		if status == "" {
			if msg.Header.Get(wire.HeaderProgress) == "" {
				return res, wire.NewProtocolError("empty frame carries neither %s nor %s",
					wire.HeaderStatus, wire.HeaderProgress)
			}
			continue // progress: the stream is alive, keep waiting
		}

		// A terminator. Its sequence is the gap check: it must name the
		// last content frame this caller actually saw.
		if end := msg.Header.Get(wire.HeaderSeq); end != "" && wire.HeaderInt(msg.Header, wire.HeaderSeq) != lastSeq {
			return res, wire.NewProtocolError("terminator claims %s=%q but %d content frames arrived — silent truncation refused",
				wire.HeaderSeq, end, lastSeq)
		}
		res.Text = text.String()
		res.Status = status
		res.StopReason = msg.Header.Get(wire.HeaderStopReason)
		res.UsageOut = wire.HeaderInt(msg.Header, wire.HeaderUsageOut)
		res.UsageIn = wire.HeaderInt(msg.Header, wire.HeaderUsageIn)
		if m := msg.Header.Get(wire.HeaderModel); m != "" {
			res.Model = m
		}
		res.Complete = status == wire.StatusDone
		if !res.Complete {
			return res, &wire.StreamError{Code: msg.Header.Get(wire.HeaderErrorCode)}
		}
		return res, nil
	}
}
