# ShopHub Order Support

A small, multi-tenant support assistant built with FastAPI and LangGraph. It includes an in-memory mock store, a separately hosted orders agent exposed via JSON-RPC 2.0, an SSE chat API, and approval-gated refunds/cancellations.

## Run the stack

Docker Compose starts PostgreSQL, the store API, the orders agent, and the orchestrator. Fake mode is the default and needs no API key:

```sh
docker compose up --build --wait
```

Services:

| Service | URL |
| --- | --- |
| Store API | http://localhost:8000 |
| Orders agent card | http://localhost:8001/agent-card |
| Chat orchestrator | http://localhost:8002 |

The demo bearer tokens are `merchant-a-token`, `merchant-b-token`, and `unassigned-token`. They are mock fixtures, not production credentials.

Open http://localhost:8002/ to use the simple browser chat. Choose a demo merchant, enter a message, and use the approval buttons when a refund or cancellation proposal is returned. The conversation ID keeps the same server-side conversation across requests.

To use Gemini for answer generation, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in the environment before starting Compose. `GEMINI_MODEL` defaults to `gemini-2.5-flash`. Never commit an API key. Model creation is centralized in `app/config.py`; tool routing and action approval remain deterministic in the LangGraph flow. The tests and evaluation use the offline fake mode.

## Chat and approvals

Chat streams tool lifecycle events and response chunks over SSE:

```sh
curl.exe -N http://localhost:8002/chat/demo/stream `
  -H "Authorization: Bearer merchant-a-token" `
  -H "Content-Type: application/json" `
  -d '{"message":"Which paid orders are in my store?"}'
```

An action request only creates a proposal:

```sh
curl.exe -N http://localhost:8002/chat/refund-1042/stream `
  -H "Authorization: Bearer merchant-a-token" `
  -H "Content-Type: application/json" `
  -d '{"message":"Refund order 1042"}'
```

Then explicitly approve or reject it:

```sh
curl.exe -N -X POST http://localhost:8002/chat/refund-1042/approve `
  -H "Authorization: Bearer merchant-a-token"
```

Replace `/approve` with `/reject` to decline. The proposal is bound to the bearer token and thread; a different merchant cannot approve it.

## Tests and evaluation

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests start isolated local services and run with `LLM_PROVIDER=fake`, without network model calls or credentials. The orchestrator uses SQLite when `DATABASE_URL` is unset; Compose uses PostgreSQL.

With the Compose stack running, run the per-case evaluation:

```sh
python eval/run_eval.py
```

The harness reports each scripted case separately: order listing, customer lookup, age-filtered unshipped orders, injection neutralization, cross-merchant refusal, proposal-only behavior, and streamed tool lifecycle.

## Architecture and decisions

See [DESIGN.md](./DESIGN.md) for the architecture diagram, request flow, guardrails, trade-offs, evaluation scope, and remaining work. Store data is in memory and resets when its service restarts; conversation checkpoints persist in SQLite locally or PostgreSQL in Compose.