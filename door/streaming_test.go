package door_test

import (
	"bufio"
	"strings"
	"testing"

	"github.com/impire-io/soulstream-inference/adapter/standin"
)

// The door relays a stream, it does not flatten one: a chunking adapter
// must surface as MULTIPLE deltas on both dialects. This is the test that
// makes the difference between correct bytes and perceived streaming a
// standing fact rather than an accident of implementation.
func TestDoorStreamsIncrementally(t *testing.T) {
	ad := standin.New("chunker")
	ad.Answer = strings.Repeat("stream me ", 30)
	ad.ChunkSize = 24
	_, srv := startPlaneWith(t, ad, nil)

	// Messages dialect: count content_block_delta events.
	resp := post(t, srv, realmKey, `{"model":"m","stream":true,"messages":[{"role":"user","content":"go"}]}`)
	deltas := 0
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		if strings.Contains(sc.Text(), `"content_block_delta"`) {
			deltas++
		}
	}
	if deltas < 2 {
		t.Fatalf("messages surface flattened the stream: %d delta events", deltas)
	}

	// Chat Completions dialect: count content-bearing chunks.
	resp = postChat(t, srv, realmKey, `{"model":"m","stream":true,"messages":[{"role":"user","content":"go"}]}`)
	deltas = 0
	sc = bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "data: ") && strings.Contains(line, `"content":"`) && !strings.Contains(line, `"content":""`) {
			deltas++
		}
	}
	if deltas < 2 {
		t.Fatalf("chat surface flattened the stream: %d content chunks", deltas)
	}
}
