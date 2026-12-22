from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, HTTPException, Request

from app.safety import sanitize_order


STORE_URL = os.getenv("STORE_URL", "http://127.0.0.1:8000").rstrip("/")
PUBLIC_AGENT_URL = os.getenv("AGENT_PUBLIC_URL", "http://127.0.0.1:8001").rstrip("/")

app = FastAPI(title="ShopHub Orders Agent", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/agent-card")
def agent_card() -> dict[str, Any]:
    return {
        "name": "ShopHub Orders Agent",
        "description": "Merchant-scoped order lookup, listing, refund, and cancellation tools",
        "skills": [
            {"id": "list_orders", "description": "List this merchant's orders, optionally by status"},
            {"id": "lookup_order", "description": "Look up one order by id"},
            {"id": "execute_action", "description": "Execute a previously approved order action"},
        ],
        "endpoint": f"{PUBLIC_AGENT_URL}/rpc",
        "protocol": "JSON-RPC 2.0",
    }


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


@app.post("/rpc")
async def rpc(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid JSON-RPC request")

    request_id = body.get("id")
    if (
        not isinstance(body, dict)
        or body.get("jsonrpc") != "2.0"
        or "method" not in body
        or "id" not in body
    ):
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32600, "message": "Invalid Request"},
        }

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A bearer token is required")

    method = body["method"]
    if method == "auth/validate":
        auth_result = await _store_request("GET", "/auth/me", authorization)
        if isinstance(auth_result, dict) and "error" in auth_result:
            return {"jsonrpc": "2.0", "id": request_id, "result": auth_result}
        if auth_result.get("merchant") is None:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"error": "This account is not assigned to a merchant", "status_code": 403},
            }
        return {"jsonrpc": "2.0", "id": request_id, "result": {"data": {"valid": True}}}

    if method != "tools/call":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": "Method not found"},
        }
    params = body.get("params")
    if not isinstance(params, dict) or not isinstance(params.get("name"), str):
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32602, "message": "Invalid params"},
        }
    arguments = params.get("arguments", {})
    if not isinstance(arguments, dict):
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32602, "message": "Invalid params"},
        }

    result = await _call_tool(params["name"], arguments, authorization)
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def rpc_request(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": str(uuid4()),
        "method": method,
        "params": params or {},
    }
