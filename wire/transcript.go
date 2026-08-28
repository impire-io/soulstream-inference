package wire

import (
	"encoding/json"
	"fmt"
)

// The body contract: one shared codec so client and instance cannot drift.
// A request body is either a JSON transcript (Content-Type by convention;
// detected by shape here) or raw text read as a single user message. The
// plane runs inference over the whole transcript in order and holds none
// of it — context travels complete in every request, assembled by the
// caller from the record.

// Message is one turn of context. Role tells the model how to weight it;
// Participant says who produced it — attribution is data, not prompting.
type Message struct {
	Role        string `json:"role,omitempty"` // system | user | assistant
	Participant string `json:"participant,omitempty"`
	Text        string `json:"text"`
}

// Params carries sampling and provider request properties — temperature,
// max_tokens, effort, thinking budget. How hard to try lives here, never
// in a subject and never in a header; the plane forwards it to the
// adapter uninterpreted.
type Params map[string]any

// Transcript is the request body: ordered context plus parameters.
type Transcript struct {
	Messages []Message `json:"messages"`
	Params   Params    `json:"params,omitempty"`
}

// EncodeTranscript renders the body.
func EncodeTranscript(t Transcript) ([]byte, error) {
	if len(t.Messages) == 0 {
		return nil, fmt.Errorf("wire: a transcript needs at least one message")
	}
	return json.Marshal(t)
}

// DecodeBody reads a request body: a JSON transcript when it parses as
// one, otherwise the raw bytes as a single user message. The tolerance is
// deliberate — a plain-text body implies defaults — but a body that IS
// JSON and still carries no messages refuses rather than degrading to
// text.
func DecodeBody(body []byte) (Transcript, error) {
	var t Transcript
	if len(body) == 0 {
		return t, fmt.Errorf("wire: empty request body")
	}
	if body[0] == '{' {
		if err := json.Unmarshal(body, &t); err != nil {
			return t, fmt.Errorf("wire: body looks like JSON but does not decode: %w", err)
		}
		if len(t.Messages) == 0 {
			return t, fmt.Errorf("wire: transcript carries no messages")
		}
		return t, nil
	}
	return Transcript{Messages: []Message{{Role: "user", Text: string(body)}}}, nil
}

// EffortOf reads the effort parameter, empty when unset — a convenience
// for adapters; the plane itself never interprets it.
func (t Transcript) EffortOf() string {
	if t.Params == nil {
		return ""
	}
	if e, ok := t.Params["effort"].(string); ok {
		return e
	}
	return ""
}

// NumberParam reads a numeric parameter whichever way it arrived: a
// decoded JSON body lands numbers as float64 while an in-process
// transcript carries Go's own integer types. Every adapter reading a
// numeric param needs this coercion, so it lives here once.
func NumberParam(p Params, key string) (float64, bool) {
	v, ok := p[key]
	if !ok {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		// A caller assembling a transcript through a decoder with
		// UseNumber() must not silently lose its parameters.
		f, err := n.Float64()
		return f, err == nil
	}
	return 0, false
}
