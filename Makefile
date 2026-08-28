.PHONY: fmt tidy build test test-live lint check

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
	SOULSTREAM_INFERENCE_LIVE=1 go test -run TestDoorLiveHarness -v ./door/

lint:
	golangci-lint run

check: fmt tidy build test lint
