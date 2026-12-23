# ShopHub Order Support

A small, multi-tenant support assistant built with FastAPI and LangGraph. It includes an in-memory mock store, a separately hosted orders agent using Google's A2A protocol, an SSE chat API, and approval-gated refunds/cancellations.

## Run the stack

Docker Compose starts PostgreSQL, the store API, the orders agent, and the orchestrator. Fake mode is the default and needs no API key:

```sh
docker compose up --build --wait
```

Services:

| Service | URL |
| --- | --- |
| Store API | http://localhost:8000 |
| Orders agent card | http://localhost:8001/.well-known/agent-card.json |
| Chat orchestrator | http://localhost:8002 |

The demo bearer tokens are `merchant-a-token`, `merchant-b-token`, and `unassigned-token`. They are mock fixtures, not production credentials.

Open http://localhost:8002/ to use the simple browser chat. Choose a demo merchant, enter a message, and use the approval buttons when a refund or cancellation proposal is returned. The conversation ID keeps the same server-side conversation across requests.

## Model providers

The application loads its environment values through the Pydantic `Settings` class in `app/settings.py`, including values from a local `.env` file. The orchestrator uses LangChain chat-model adapters within the LangGraph answer node. Set `LLM_PROVIDER` in `.env` to select one provider; `fake` remains the default and needs no credentials.

The local service URL defaults in `.env.example` are for running services directly on the host. Compose sets its own internal service URLs (`store`, `orders-agent`, and `database`) because container loopback addresses differ from host addresses. For Compose on Windows, it also sets the Ollama endpoint to `host.docker.internal`; local runs use `localhost`. `ORCHESTRATOR_URL` is used by the local evaluation script.

| Provider | Required settings | Example model |
| --- | --- | --- |
| Gemini | `GEMINI_API_KEY`, `GEMINI_MODEL` | `gemini-2.5-flash` |
| Anthropic (`claude` alias) | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | `claude-haiku-5-5` |
| OpenAI (`gpt` alias) | `OPENAI_API_KEY`, `OPENAI_MODEL` | `gpt-5-nano` |
| Ollama | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | `llama3.2` |

For example, set `LLM_PROVIDER=anthropic` to use Claude. Do not commit API keys. For Ollama, run Ollama on the host and pull the selected model (for example, `ollama pull llama3.2`). Compose on Windows uses `http://host.docker.internal:11434`; direct local Python runs use `http://localhost:11434`.

Model creation is centralized in `app/config.py`; tool routing and action approval remain deterministic in the LangGraph flow. The tests and evaluation use the offline fake mode.

The orchestrator discovers the orders agent through its A2A Agent Card and sends A2A messages for merchant validation and order skills. The bearer token is forwarded unchanged to the agent; the mock store remains a REST data API.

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