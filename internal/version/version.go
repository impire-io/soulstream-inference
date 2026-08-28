// Package version carries the build-stamped version string.
package version

// Version is stamped by the build (Makefile locally, goreleaser on
// release); "dev" when unstamped.
var Version = "dev"
