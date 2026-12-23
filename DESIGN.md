# Design notes

## Architecture

```text
Merchant client
    | bearer token + message; SSE response
    v
Orchestrator :8002 (LangGraph, approval flow, checkpoint)
    | discovers the A2A Agent Card, then sends A2A messages/tasks
    | forwards the original Authorization header unchanged
    v
Orders agent :8001
    | scoped REST requests; same bearer token
    v
Mock store API :8000

Conversation checkpoint: SQLite in local development / PostgreSQL in Compose
```

## One turn

The orchestrator validates the bearer through the orders agent, which checks `/auth/me` at the store and rejects valid-but-unassigned accounts. It hashes the bearer only to namespace the LangGraph thread; the credential itself is not placed in graph state or model context. LangGraph routes an order request to a tool node. The tool node discovers the standard A2A Agent Card and sends a `SendMessage` request for the relevant skill. Skill inputs and results are JSON carried in A2A text parts; the sub-agent forwards the caller's original Authorization header to the store. A legacy lookup response with HTTP 200 and `status: false` is converted into an explicit not-found tool result.

The orders agent removes email and phone fields and neutralizes instruction-like customer notes before returning data. The orchestrator sanitizes tool results again before any Gemini request. SSE emits tool-started/tool-finished events and response chunks. A refund or cancellation first looks up the order and persists a proposal with merchant, current/new state, and amount. Only the explicit `/approve` endpoint executes it; `/reject` clears it without a store mutation.

## Trade-offs and cuts

- The mock store and its three bearer tokens are intentionally in-memory fixtures, not an authentication or payment system. Store mutations reset on restart.
- The order sub-agent uses the official A2A SDK, with an in-memory task store and a narrow set of skills. The mock store remains a separate REST data API.
- Tool routing and state-changing behavior are deterministic. Gemini (through one model factory) is used for natural-language answers; fake mode avoids all model requests and is the default for tests and Compose.
- SQLite is the local checkpoint default to keep development self-contained. Compose uses PostgreSQL with the LangGraph PostgreSQL checkpointer. The checkpoint stores chat history and pending proposals, but never bearer credentials.
- There is no user registration, real payment processor, production-grade rate limiting, or persistent mock-store database. These are outside the take-home core.

## Evaluation, cost, and latency

`python eval/run_eval.py` reports seven independent outcomes and does not blend them into one score. Pytest additionally checks tenant isolation, valid-but-unassigned rejection, proposal/approve/reject, note/contact sanitization, and conversation recovery after an orchestrator restart.

Fake mode has no model cost and is intended to complete a local turn in well under a second; this is a design estimate, not a benchmark. A typical Gemini turn should carry only a small order result and short conversation history (roughly up to 1k input and 200 output tokens for a simple question). At illustrative rates of $0.30/M input and $2.50/M output tokens, that is about $0.0008 per turn. Actual pricing, context size, and latency depend on the selected Gemini model, account, and network; no live Gemini request was made for this submission.

## With another week

I would add durable, tenant-scoped store data and real identity verification; exercise concurrency and persistence against PostgreSQL in CI; add structured audit logs and a per-merchant rate limit; broaden adversarial tests for tool output and approval races; and measure Gemini quality, latency, and cost over a larger evaluation set.

## AI assistance

An AI coding assistant (Copilot SDK in VS Code) was used during implementation. Gemini is the selectable real-model provider; fake mode was used for local validation. No API credentials are included.
