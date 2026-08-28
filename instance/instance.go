// Package instance is the plane's server side: one instance wraps exactly
// one model behind one adapter and subscribes only to the capability
// subjects it can serve — subscription IS the capability declaration, and
// adding a model to the realm is starting a process, not editing a map.
//
// The instance is stateless per request: full context arrives in the body,
// nothing is cached between requests, and an instance may die
// mid-conversation with zero effect — the property queue-group balancing
// depends on. Provider credentials are the adapter's construction-time
// business (the deployment resolves them from its own custody and hands
// them to the adapter); nothing in this package reads a secret.
package instance

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/nats-io/nats.go"
	"github.com/nats-io/nats.go/micro"

	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/wire"
)

// Adapter turns one request into provider calls and streamed chunks. One
// adapter, one model — the pairing is the instance.
type Adapter interface {
	// Model names what this adapter wraps — instance metadata, resolved
	// by callers, never a request parameter.
	Model() string
	// Generate runs one inference over the whole transcript in order,
	// emitting output chunks as they exist. Returning an error abandons
	// the reply with an error terminator carrying the code (a
	// *wire.StreamError's code is used verbatim; any other error maps to
	// backend_unavailable). Chunks already emitted stand with the caller,
	// and the Final returned BESIDE an error meters them — populate what
	// is known (usage seen so far) even on the error path.
	//
	// Two duties every adapter carries, with nothing in the compiler to
	// remind its author: a provider stream that ends without its own
	// terminal marker must be refused as an error, never returned as a
	// clean Final — short text marked complete is the exact failure the
	// grammar exists to prevent, entering through the one door the
	// grammar cannot watch; and the provider credential is
	// construction-time config, never read from an environment or store
	// inside the adapter.
	Generate(ctx context.Context, t wire.Transcript, emit func(chunk []byte) error) (wire.Final, error)
}

// Config declares one instance.
type Config struct {
	// Capability names the pool this instance serves ("chat", ...).
	Capability string
	// Tags are open-ended instance metadata callers filter on at resolve
	// time ("region:eu,gpu:blackwell"). The model tag is added for free.
	Tags string
	// Formats lists accepted body formats, metadata-only in this slice.
	Formats string
	// RunTimeout bounds one Generate. Zero: 5m.
	RunTimeout time.Duration
}

// Instance is one running plane member.
type Instance struct {
	svc micro.Service
	id  string
}

// ID is the instance's discovery identity — the unicast suffix.
func (in *Instance) ID() string { return in.id }

// Stop deregisters and stops serving. In-flight requests finish; nothing
// else needs doing, because nothing is held.
func (in *Instance) Stop() error { return in.svc.Stop() }

// Serve registers the instance on its capability subjects: the shared
// anycast queue group, and its own unicast suffix (a queue group of one).
func Serve(nc *nats.Conn, cfg Config, adapter Adapter) (*Instance, error) {
	if cfg.Capability == "" {
		return nil, fmt.Errorf("instance: a capability is required")
	}
	if adapter == nil || adapter.Model() == "" {
		return nil, fmt.Errorf("instance: an adapter wrapping a named model is required")
	}
	if cfg.RunTimeout == 0 {
		cfg.RunTimeout = 5 * time.Minute
	}
	tags := "model:" + adapter.Model()
	if cfg.Tags != "" {
		tags += "," + cfg.Tags
	}
	svc, err := micro.AddService(nc, micro.Config{
		Name:    client.ServiceName,
		Version: "0.1.0",
		Metadata: map[string]string{
			"model":      adapter.Model(),
			"capability": cfg.Capability,
			"tags":       tags,
			"formats":    cfg.Formats,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("instance: register: %w", err)
	}
	in := &Instance{svc: svc, id: svc.Info().ID}

	handler := micro.HandlerFunc(func(req micro.Request) {
		serveOne(nc, cfg, adapter, req)
	})
	anycast := client.AnycastSubject(cfg.Capability)
	if err := svc.AddEndpoint(cfg.Capability, handler,
		micro.WithEndpointSubject(anycast),
		micro.WithEndpointQueueGroup("infer-"+cfg.Capability)); err != nil {
		_ = svc.Stop()
		return nil, fmt.Errorf("instance: anycast endpoint: %w", err)
	}
	if err := svc.AddEndpoint(cfg.Capability+"-direct", handler,
		micro.WithEndpointSubject(client.UnicastSubject(cfg.Capability, in.id)),
		micro.WithEndpointQueueGroup(in.id)); err != nil {
		_ = svc.Stop()
		return nil, fmt.Errorf("instance: unicast endpoint: %w", err)
	}
	if err := nc.Flush(); err != nil {
		_ = svc.Stop()
		return nil, fmt.Errorf("instance: flush: %w", err)
	}
	return in, nil
}

// serveOne answers one request: decode, generate, frame. The reply shape
// is the caller's wish overruled by the payload budget — a one-shot that
// would not fit streams regardless, and the first frame's sequence tells
// the caller which case it got.
func serveOne(nc *nats.Conn, cfg Config, adapter Adapter, req micro.Request) {
	inbox := req.Reply()
	publish := func(msg *nats.Msg) {
		_ = nc.PublishMsg(msg)
	}

	transcript, err := wire.DecodeBody(req.Data())
	if err != nil {
		publish(wire.ErrorTerminator(inbox, 0, wire.ErrCodeBadRequest, wire.Final{}))
		_ = nc.Flush()
		return
	}
	asked := req.Headers().Get(wire.HeaderStream) == "true"
	maxPayload := nc.MaxPayload()

	ctx, cancel := context.WithTimeout(context.Background(), cfg.RunTimeout)
	defer cancel()

	if asked {
		streamReply(ctx, nc, adapter, transcript, inbox, maxPayload)
		return
	}

	// One-shot wish: buffer the whole result, then decide by size.
	var buf []byte
	final, err := adapter.Generate(ctx, transcript, func(chunk []byte) error {
		buf = append(buf, chunk...)
		return nil
	})
	if err != nil {
		publish(wire.ErrorTerminator(inbox, 0, errCode(err), final))
		_ = nc.Flush()
		return
	}
	if len(buf) == 0 {
		publish(wire.ErrorTerminator(inbox, 0, wire.ErrCodeBackendUnavailable, final))
		_ = nc.Flush()
		return
	}
	// The one-shot budget is exact: the built reply's body plus its own
	// serialized headers under max_payload. An oversized result streams
	// regardless of the wish.
	oneShot := final
	oneShot.StopReason = stopOf(final)
	if msg, err := wire.OneShotReply(inbox, buf, oneShot, adapter.Model()); err == nil && wire.Fits(msg, maxPayload) {
		publish(msg)
		_ = nc.Flush()
		return
	}
	seq := 0
	for off := 0; off < len(buf); {
		limit := wire.MaxFrameBody(maxPayload, seq+1)
		end := off + limit
		if end > len(buf) {
			end = len(buf)
		}
		frame, err := wire.ContentFrame(inbox, seq+1, buf[off:end])
		if err != nil {
			publish(wire.ErrorTerminator(inbox, seq, wire.ErrCodeBackendUnavailable, final))
			_ = nc.Flush()
			return
		}
		seq++
		publish(frame)
		off = end
	}
	publish(wire.DoneTerminator(inbox, seq, oneShot, adapter.Model()))
	_ = nc.Flush()
}

// streamReply frames chunks as the adapter emits them, splitting any chunk
// that exceeds the per-frame budget (computed per frame — the budget
// shrinks as the sequence gains digits).
func streamReply(ctx context.Context, nc *nats.Conn, adapter Adapter, t wire.Transcript, inbox string, maxPayload int64) {
	seq := 0
	emit := func(chunk []byte) error {
		for len(chunk) > 0 {
			limit := wire.MaxFrameBody(maxPayload, seq+1)
			part := chunk
			if len(part) > limit {
				part = chunk[:limit]
			}
			frame, err := wire.ContentFrame(inbox, seq+1, part)
			if err != nil {
				return err
			}
			if err := nc.PublishMsg(frame); err != nil {
				return err
			}
			seq++
			chunk = chunk[len(part):]
		}
		return nil
	}
	final, err := adapter.Generate(ctx, t, emit)
	if err != nil {
		// The partial Final beside the error meters the output that stands.
		_ = nc.PublishMsg(wire.ErrorTerminator(inbox, seq, errCode(err), final))
		_ = nc.Flush()
		return
	}
	if seq == 0 {
		// A clean finish that emitted nothing is the streamed cousin of the
		// one-shot's empty-buffer refusal: an answer with no answer in it.
		_ = nc.PublishMsg(wire.ErrorTerminator(inbox, 0, wire.ErrCodeBackendUnavailable, final))
		_ = nc.Flush()
		return
	}
	done := final
	done.StopReason = stopOf(final)
	_ = nc.PublishMsg(wire.DoneTerminator(inbox, seq, done, adapter.Model()))
	_ = nc.Flush()
}

func stopOf(f wire.Final) string {
	if f.StopReason == "" {
		return wire.StopEnd
	}
	return f.StopReason
}

func errCode(err error) string {
	var se *wire.StreamError
	if errors.As(err, &se) && se.Code != "" {
		return se.Code
	}
	return wire.ErrCodeBackendUnavailable
}
