.PHONY: fmt tidy build test test-live test-live-anthropic test-live-openai lint check

# Stamp the binary with a real version for local builds; goreleaser sets the tag
# on release. Override with `make build VERSION=x.y.z`.
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
LDFLAGS := -X github.com/impire-io/soulstream-inference/internal/version.Version=$(VERSION)

# Format all Go source (gofmt); golangci-lint's formatters also cover goimports.
fmt:
	gofmt -w .

# Keep go.mod/go.sum honest.
tidy:
	go mod tidy

build:
	go build ./...
	go build -ldflags "$(LDFLAGS)" -o bin/ ./cmd/...

# All tests, no skips. Hermetic: embedded NATS servers, the stand-in adapter.
test:
	go test ./...

# The live arm: a real harness (claude on PATH) thinks through the door.
# Not part of the default gate — CI has no harness; a person's machine does.
test-live:
	SOULSTREAM_INFERENCE_LIVE=1 go test -tags live -run TestDoorLiveHarness -v ./door/

# The provider arm: a real credential, a real model, one answer through the
# plane. Fails rather than skips when the key is absent — running it is a
# person's deliberate act, so a green run means the provider answered.
test-live-anthropic:
	SOULSTREAM_INFERENCE_LIVE=1 go test -tags live -run TestAnthropicLiveProvider -v ./adapter/anthropic/

# The same arm for the Chat Completions dialect. OPENAI_BASE_URL points it at
# any server that speaks it (Ollama, vLLM, LM Studio, llama.cpp), and with a
# base URL set OPENAI_API_KEY may be empty — a local runtime is keyless.
# OPENAI_MODEL overrides the default gpt-4o-mini.
test-live-openai:
	SOULSTREAM_INFERENCE_LIVE=1 go test -tags live -run TestOpenAILiveProvider -v ./adapter/openai/

lint:
	golangci-lint run

check: fmt tidy build test lint
