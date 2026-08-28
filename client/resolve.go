package client

import (
	"encoding/json"
	"strings"
	"time"

	"github.com/nats-io/nats.go"
)

// ServiceName is the micro service every instance registers as; the
// discovery subject $SRV.INFO.<ServiceName> is the resolve surface — the
// fleet is the matrix, and "which models can I reach right now" is a
// scatter over it. There is no bespoke capability endpoint.
const ServiceName = "infer"

// Instance is one resolved plane member: its id, the model it wraps, and
// its tags — everything a choosy caller filters on.
type Instance struct {
	ID       string
	Model    string
	Tags     map[string]string
	Formats  []string
	Metadata map[string]string
}

// Resolve scatters the discovery subject and gathers every live instance.
// window bounds the gather; instances answering later are simply not in
// this snapshot — resolution reads the fleet, it never locks it.
func Resolve(nc *nats.Conn, window time.Duration) ([]Instance, error) {
	inbox := nats.NewInbox()
	sub, err := nc.SubscribeSync(inbox)
	if err != nil {
		return nil, err
	}
	defer func() { _ = sub.Unsubscribe() }()
	if err := nc.PublishRequest("$SRV.INFO."+ServiceName, inbox, nil); err != nil {
		return nil, err
	}

	var out []Instance
	deadline := time.Now().Add(window)
	for {
		msg, err := sub.NextMsg(time.Until(deadline))
		if err != nil {
			return out, nil // the window closing is the normal end
		}
		var info struct {
			ID       string            `json:"id"`
			Metadata map[string]string `json:"metadata"`
		}
		if err := json.Unmarshal(msg.Data, &info); err != nil {
			continue
		}
		inst := Instance{ID: info.ID, Metadata: info.Metadata, Tags: map[string]string{}}
		inst.Model = info.Metadata["model"]
		if f := info.Metadata["formats"]; f != "" {
			inst.Formats = strings.Split(f, ",")
		}
		for _, kv := range strings.Split(info.Metadata["tags"], ",") {
			if k, v, ok := strings.Cut(kv, ":"); ok {
				inst.Tags[k] = v
			}
		}
		out = append(out, inst)
	}
}

// AnycastSubject is the capability's shared subject — the queue group
// decides which instance serves. An inference capability is a realm tool,
// so agent reachability is the shipped capability-minting machinery.
func AnycastSubject(capability string) string {
	return "SOULSTREAM.SVC.infer-" + capability
}

// UnicastSubject addresses one resolved instance — a queue group of one,
// nothing in between. Pinning is infrastructure's act: the agent scope's
// exact-token tag template deliberately does not cover instance suffixes.
func UnicastSubject(capability, instanceID string) string {
	return AnycastSubject(capability) + "." + instanceID
}
