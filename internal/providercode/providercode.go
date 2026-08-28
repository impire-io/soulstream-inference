// Package providercode holds the error codes adapters share.
//
// These do not live in wire because wire's vocabulary is provider-agnostic:
// the grammar names conditions the plane itself can reach, and a provider
// refusing a credential is not one of them. The instance carries a
// *wire.StreamError's code verbatim, so an adapter's own word travels the
// wire without wire having to know it.
//
// They do not live in each adapter either. A caller reading
// Infer-Error-Code sees one string whichever provider answered, so the
// string IS a shared vocabulary in effect; two adapters holding their own
// copy of it would make drift a matter of nobody noticing. Each adapter
// re-exports these under its own name — the caller-facing constant stays
// on the package it belongs to; the literal exists once.
package providercode

const (
	// Auth says the provider refused the credential.
	Auth = "provider_auth"
	// RateLimited says the provider refused the pace.
	RateLimited = "provider_rate_limited"
)
