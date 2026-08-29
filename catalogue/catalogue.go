// Package catalogue is the virtual-name catalogue's stored shape — the
// one definition every hand writes and every resolver reads.
//
// The catalogue's durable home is a realm KV bucket (the product
// wiring's decision, made in soulstream spec 014); this package carries
// the bucket's name, its canonical config for whoever provisions it,
// and the entry codec, so the product's verbs and any console surface
// write byte-identical entries. It holds no connection and creates
// nothing: the handle is the caller's, and so is provisioning — the
// plane's census (no stream, no KV, no bucket) stands.
//
// The name grammar is the record's, not the substrate's: callers that
// accept names from people validate them with soulstream-core's
// identity.CheckName before calling Set. This package deliberately does
// not know the record.
package catalogue

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"

	"github.com/nats-io/nats.go/jetstream"

	"github.com/impire-io/soulstream-inference/client"
)

// Bucket is the realm KV the names live in.
const Bucket = "soulstream-inference-catalogue"

// Config is the bucket's canonical shape, for whichever hand provisions
// it create-or-report. History stays 1: the catalogue is the present
// truth, not a log — the record holds histories.
func Config() jetstream.KeyValueConfig {
	return jetstream.KeyValueConfig{
		Bucket:      Bucket,
		Description: "virtual model names for the inference plane",
		History:     1,
	}
}

// Entry is one virtual name's route descriptor as the bucket stores it.
// Capability names the pool; ModelPin, when set, resolves to the one
// instance wrapping exactly that model; Tags narrow candidates (all
// must match); DefaultParams fill gaps the request leaves — how hard to
// try is a parameter a name may default, never a route.
type Entry struct {
	Capability    string            `json:"capability"`
	ModelPin      string            `json:"model_pin,omitempty"`
	Tags          map[string]string `json:"tags,omitempty"`
	DefaultParams map[string]any    `json:"default_params,omitempty"`
}

// Descriptor is the entry as the resolver reads it.
func (e Entry) Descriptor() client.Descriptor {
	return client.Descriptor{
		Capability:    e.Capability,
		ModelPin:      e.ModelPin,
		Tags:          e.Tags,
		DefaultParams: e.DefaultParams,
	}
}

// Encode is the one wire form. An entry without a capability is not an
// entry — the refusal lives in the codec so every hand refuses alike.
func (e Entry) Encode() ([]byte, error) {
	if e.Capability == "" {
		return nil, errors.New("catalogue: a model name needs a capability — the pool it resolves into")
	}
	return json.Marshal(e)
}

// Decode reads the wire form back, refusing what does not parse.
func Decode(b []byte) (Entry, error) {
	var e Entry
	if err := json.Unmarshal(b, &e); err != nil {
		return Entry{}, fmt.Errorf("catalogue: the entry does not decode: %w", err)
	}
	return e, nil
}

// Named is one entry as a listing shows it.
type Named struct {
	Name  string
	Entry Entry
}

// Set points a name at an entry on the handed bucket. The name's grammar
// is the caller's duty (see the package comment).
func Set(ctx context.Context, kv jetstream.KeyValue, name string, e Entry) error {
	body, err := e.Encode()
	if err != nil {
		return err
	}
	if _, err := kv.Put(ctx, name, body); err != nil {
		return fmt.Errorf("catalogue: write %q: %w", name, err)
	}
	return nil
}

// Get reads one name, reporting absence rather than erroring on it: a
// name nobody has pointed anywhere is an ordinary answer.
func Get(ctx context.Context, kv jetstream.KeyValue, name string) (Entry, bool, error) {
	entry, err := kv.Get(ctx, name)
	if errors.Is(err, jetstream.ErrKeyNotFound) {
		return Entry{}, false, nil
	}
	if err != nil {
		return Entry{}, false, fmt.Errorf("catalogue: read %q: %w", name, err)
	}
	e, err := Decode(entry.Value())
	if err != nil {
		return Entry{}, false, fmt.Errorf("catalogue: %q: %w", name, err)
	}
	return e, true, nil
}

// Delete removes one name. Deleting a name nobody wrote is an ordinary
// success — the catalogue ends in the same state either way.
func Delete(ctx context.Context, kv jetstream.KeyValue, name string) error {
	if err := kv.Delete(ctx, name); err != nil && !errors.Is(err, jetstream.ErrKeyNotFound) {
		return fmt.Errorf("catalogue: delete %q: %w", name, err)
	}
	return nil
}

// List reads every name, sorted. No keys is an ordinary empty.
func List(ctx context.Context, kv jetstream.KeyValue) ([]Named, error) {
	keys, err := kv.Keys(ctx)
	if err != nil {
		if errors.Is(err, jetstream.ErrNoKeysFound) {
			return nil, nil
		}
		return nil, fmt.Errorf("catalogue: list: %w", err)
	}
	sort.Strings(keys)
	out := make([]Named, 0, len(keys))
	for _, k := range keys {
		e, found, err := Get(ctx, kv, k)
		if err != nil {
			return nil, err
		}
		if found {
			out = append(out, Named{Name: k, Entry: e})
		}
	}
	return out, nil
}
