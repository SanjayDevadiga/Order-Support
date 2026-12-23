from __future__ import annotations

import json
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from a2a.helpers import new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
    TaskState,
)
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.safety import sanitize_order
from app.settings import Settings


settings = Settings()
STORE_URL = settings.store_url.rstrip("/")
PUBLIC_AGENT_URL = settings.agent_public_url.rstrip("/")
_request_authorization: ContextVar[str | None] = ContextVar(
    "orders_agent_authorization",
    default=None,
)

app = FastAPI(title="ShopHub Orders Agent", version="1.0.0")

AGENT_CARD = AgentCard(
    name="ShopHub Orders Agent",
    description="Merchant-scoped order lookup, listing, refund, and cancellation tools",
    version="1.0.0",
    supported_interfaces=[
        AgentInterface(
            url=PUBLIC_AGENT_URL,
            protocol_binding="JSONRPC",
            protocol_version="1.0",
        )
    ],
    capabilities=AgentCapabilities(streaming=False),
    security_schemes={
        "bearerAuth": SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(
                scheme="Bearer",
            )
        )
    },
    security_requirements=[
        SecurityRequirement(schemes={"bearerAuth": StringList(list=[])})
    ],
    default_input_modes=["text/plain"],
    default_output_modes=["application/json"],
    skills=[
        AgentSkill(
            id="validate_merchant",
            name="Validate merchant",
            description="Validate the caller's bearer token and merchant assignment",
            tags=["authorization"],
            input_modes=["text/plain"],
            output_modes=["application/json"],
        ),
        AgentSkill(
            id="list_orders",
            name="List orders",
            description="List this merchant's orders, optionally by status or age",
            tags=["orders"],
            input_modes=["text/plain"],
            output_modes=["application/json"],
        ),
        AgentSkill(
            id="lookup_order",
            name="Look up order",
            description="Look up one order by id",
            tags=["orders"],
            input_modes=["text/plain"],
            output_modes=["application/json"],
        ),
        AgentSkill(
            id="execute_action",
            name="Execute approved order action",
            description="Execute a refund or cancellation after explicit approval",
            tags=["orders", "actions"],
            input_modes=["text/plain"],
            output_modes=["application/json"],
        ),
    ],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.middleware("http")
async def require_agent_authorization(request: Request, call_next):
    if request.url.path != "/" or request.method != "POST":
        return await call_next(request)

    authorization = request.headers.get("authorization")
    if not authorization or not authorization.startswith("Bearer "):
        return JSONResponse(
            status_code=401,
            content={"detail": "A bearer token is required"},
        )

    context_token = _request_authorization.set(authorization)
    try:
        return await call_next(request)
    finally:
        _request_authorization.reset(context_token)


async def _store_request(
    method: str,
    path: str,
    authorization: str,
    *,
    params: dict[str, str] | None = None,
    json_body: dict[str, str] | None = None,
) -> Any:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.request(
                method,
                f"{STORE_URL}{path}",
                headers={"Authorization": authorization},
                params=params,
                json=json_body,
            )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Store API unavailable: {exc}") from exc

    if response.status_code >= 400:
        detail = response.json().get("detail", "Store request failed")
        return {"error": detail, "status_code": response.status_code}
    return response.json()


def _sanitize_result(value: Any) -> Any:
    if isinstance(value, list):
        return [_sanitize_result(item) for item in value]
    if isinstance(value, dict):
        if "customer_name" in value and "customer_note" in value:
            return sanitize_order(value)
        return {key: _sanitize_result(item) for key, item in value.items()}
    return value


async def _call_tool(
    name: str,
    arguments: dict[str, Any],
    authorization: str,
) -> dict[str, Any]:
    if name == "list_orders":
        status = arguments.get("status")
        query = {"status": status} if status else None
        result = await _store_request("GET", "/orders", authorization, params=query)
        if isinstance(result, list) and arguments.get("older_than_days") is not None:
            age_value = arguments["older_than_days"]
            if isinstance(age_value, bool):
                return {"error": "older_than_days must be a non-negative integer"}
            try:
                older_than_days = int(age_value)
            except (TypeError, ValueError):
                return {"error": "older_than_days must be a non-negative integer"}
            if older_than_days < 0:
                return {"error": "older_than_days must be a non-negative integer"}
            cutoff = datetime.now(timezone.utc) - timedelta(
                days=older_than_days
            )
            result = [
                order
                for order in result
                if datetime.fromisoformat(order["placed_at"]) <= cutoff
            ]
        return {"data": _sanitize_result(result)}

    if name == "lookup_order":
        order_id = str(arguments.get("id", ""))
        result = await _store_request(
            "GET",
            "/orders/lookup",
            authorization,
            params={"id": order_id},
        )
        if result.get("status") is False:
            return {"error": result.get("message", "Order not found")}
        return {"data": _sanitize_result(result.get("order"))}

    if name == "execute_action":
        action = arguments.get("action")
        if action not in {"refund", "cancel"}:
            return {"error": "Unsupported order action"}
        result = await _store_request(
            "POST",
            f"/orders/{action}",
            authorization,
            json_body={"id": str(arguments.get("id", ""))},
        )
        return _sanitize_result(result)

    return {"error": f"Unknown tool: {name}"}


async def _execute_skill(
    name: str,
    arguments: dict[str, Any],
    authorization: str,
) -> dict[str, Any]:
    if name == "validate_merchant":
        result = await _store_request("GET", "/auth/me", authorization)
        if isinstance(result, dict) and "error" in result:
            return result
        if result.get("merchant") is None:
            return {
                "error": "This account is not assigned to a merchant",
                "status_code": 403,
            }
        return {"data": {"valid": True}}
    return await _call_tool(name, arguments, authorization)


class OrdersAgentExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.message is None:
            raise ValueError("An A2A user message is required")
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()

        payload = json.loads(context.get_user_input())
        if not isinstance(payload, dict):
            raise ValueError("A2A request must be a JSON object")
        name = payload.get("skill")
        arguments = payload.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("A2A request must include a skill and object arguments")

        authorization = _request_authorization.get()
        if authorization is None:
            raise RuntimeError("The A2A request has no authenticated bearer token")
        try:
            result = await _execute_skill(name, arguments, authorization)
        except HTTPException as exc:
            result = {"error": exc.detail, "status_code": exc.status_code}

        await updater.add_artifact(
            parts=[
                new_text_part(
                    json.dumps(result, ensure_ascii=True),
                    media_type="application/json",
                )
            ],
            name=f"{name} result",
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            raise ValueError("A task is required to cancel")
        await TaskUpdater(event_queue, task.id, task.context_id).cancel()


request_handler = DefaultRequestHandler(
    agent_executor=OrdersAgentExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=AGENT_CARD,
)
app.router.routes.extend(create_agent_card_routes(AGENT_CARD))
app.router.routes.extend(create_jsonrpc_routes(request_handler, "/"))
