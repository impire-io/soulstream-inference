package client

import (
	"fmt"
	"time"

	"github.com/nats-io/nats.go"

	"github.com/impire-io/soulstream-inference/wire"
)

// The virtual-name catalogue: a NAME resolves infrastructure-side to a
// route descriptor, and re-pointing the name moves traffic — and default
// parameters — with zero caller change. The concrete model stays an
// instance attribute; a name is a routing handle, never the model. The
// catalogue's durable home (a realm KV the resolvers watch) is the
// product wiring's decision; this package carries the descriptor and the
// resolution, storage-agnostic.

// Descriptor is what a virtual model name points at.
type Descriptor struct {
	// Capability names the pool ("chat", ...). Required.
	Capability string
	// ModelPin, when set, resolves to the one instance wrapping exactly
	// that model and addresses it directly. Empty means anycast — the
	// queue group decides.
	ModelPin string
	// Tags, when set, narrow candidates by instance tags (all must
	// match); the caller's own policy picks among survivors — this
	// package picks the first, deterministically by resolve order.
	Tags map[string]string
	// DefaultParams merge under the request's params: the request wins,
	// the descriptor fills gaps. Effort defaults live here — how hard to
	// try is a request property a name may default, never a route.
	DefaultParams wire.Params
}

// Route resolves the descriptor to a concrete subject. Anycast needs no
// resolve at all; a pin or tag predicate scatters the discovery surface
// and picks. A descriptor nobody serves routes to a subject nobody
// serves — and the request then answers no-responders, truthfully.
func (d Descriptor) Route(nc *nats.Conn, resolveWindow time.Duration) (string, error) {
	if d.Capability == "" {
		return "", fmt.Errorf("inference catalogue: a descriptor needs a capability")
	}
	if d.ModelPin == "" && len(d.Tags) == 0 {
		return AnycastSubject(d.Capability), nil
	}
	instances, err := Resolve(nc, resolveWindow)
	if err != nil {
		return "", err
	}
	for _, in := range instances {
		if d.ModelPin != "" && in.Model != d.ModelPin {
			continue
		}
		match := true
		for k, v := range d.Tags {
			if in.Tags[k] != v {
				match = false
				break
			}
		}
		if match {
			return UnicastSubject(d.Capability, in.ID), nil
		}
	}
	return "", fmt.Errorf("inference catalogue: no instance matches (model=%q tags=%v)", d.ModelPin, d.Tags)
}

// Apply merges the descriptor's default params under the transcript's own
// — the request wins, the name fills gaps.
func (d Descriptor) Apply(t wire.Transcript) wire.Transcript {
	if len(d.DefaultParams) == 0 {
		return t
	}
	merged := wire.Params{}
	for k, v := range d.DefaultParams {
		merged[k] = v
	}
	for k, v := range t.Params {
		merged[k] = v
	}
	t.Params = merged
	return t
}
