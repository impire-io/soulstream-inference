# soulstream-inference — the mind

The Soulstream realm serves its agents' thinking: a fleet of
**stateless, single-model instances** behind capability subjects, the
model an **instance attribute** callers resolve for (never a request
parameter), provider credentials custodied **instance-side** so
harnesses think **credential-free** through a small HTTP door — and the
**record stays the only record**: the plane holds no conversation
state, ever.

Design and journey live in the ecosystem headquarters
([impire-io/soul-hq](https://github.com/impire-io/soul-hq), design
`02-DESIGN/soulstream-inference/0001-the-inference-plane.md`); this
repository is the code.

## The founding articles

- **Stateless per request.** Full context travels in every request; any
  instance serves any request; an instance may die mid-conversation
  with zero effect. This is the property queue-group balancing depends
  on, and it is non-negotiable.
- **One instance, one model.** Subscription is the capability
  declaration. Adding a model to the realm is starting a process.
- **An inference capability is a realm tool.** Subjects live at
  `SOULSTREAM.SVC.infer-<capability>`, so agent reachability rides the
  ecosystem's capability-minting machinery with zero scope widening.
  Agents anycast; infrastructure resolves and pins.
- **Meaning lives in headers; emptiness selects the control plane.**
  Content frames with strictly consecutive sequences, one empty-payload
  terminator carrying status, stop reason, and usage. The grammar's
  enemy is silent truncation, and its invariants refuse as protocol
  errors.
- **No router, no orchestration, no conversation store.** Anycast,
  resolve, pin — anything smarter is a client. One request, one
  generation. The record is the conversation.

## What is here

| Package | What it is |
|---|---|
| `wire` | The grammar and the body contract: headers, frame builders with enforced invariants, the per-frame payload budget, the transcript codec. |
| `client` | The caller's side: the one `Collect` loop for every reply shape, `Resolve` over the micro discovery surface, the catalogue `Descriptor` (names, not routes). |
| `instance` | The plane's server side: the `Adapter` seam, `Serve` registering anycast + unicast endpoints, the reply shaped by the caller's wish overruled by the payload budget. |
| `adapter/standin` | The deterministic stand-in every hermetic gate runs against. |
| `adapter/anthropic` | The first real provider: transcript to Messages API, the provider's SSE consumed as it arrives, credential handed in at construction. |
| `adapter/openai` | The Chat Completions dialect — OpenAI, Ollama, vLLM, LM Studio, llama.cpp. Keyless against an explicit base URL, because a local runtime authenticates nobody. |
| `door` | The HTTP front harnesses think through, in both shapes: Messages API (`/v1/messages`, `X-Api-Key`) and Chat Completions (`/v1/chat/completions`, `/v1/models`, `Authorization: Bearer`). One realm-key check, SSE + one-shot on each. Custodies nothing. |
| `cmd/soulstream-inference` | `serve` (one instance), `door`, `version`. |

## Gates

```
make check              # fmt tidy build test lint — hermetic, no provider anywhere
make test-live          # the real-harness arm: claude on PATH thinks through the door
make test-live-anthropic  # the provider arm: ANTHROPIC_API_KEY, one real answer
make test-live-openai     # the same for the Chat Completions dialect: OPENAI_API_KEY,
                          # or OPENAI_BASE_URL alone for a keyless local runtime
```

The live arms fail rather than skip when their gate is not met — running one
is a person's deliberate act, so a green run means the provider answered.

## License

[Sustainable Use License](LICENSE).
