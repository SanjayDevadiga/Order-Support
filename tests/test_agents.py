from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ServiceStack:
    def __init__(self, workdir: Path):
        self.store_port = _free_port()
        self.agent_port = _free_port()
        self.orchestrator_port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.orchestrator_port}"
        self.store_url = f"http://127.0.0.1:{self.store_port}"
        self.env = os.environ.copy()
        self.env.update(
            {
                "STORE_URL": self.store_url,
                "AGENT_PUBLIC_URL": f"http://127.0.0.1:{self.agent_port}",
                "ORDERS_AGENT_DISCOVERY_URL": f"http://127.0.0.1:{self.agent_port}",
                "CHAT_DB_PATH": str(workdir / "checkpoints.sqlite"),
                "LLM_PROVIDER": "fake",
                "PYTHONPATH": str(ROOT),
            }
        )
        self.processes: dict[str, subprocess.Popen] = {}
        self.start("store", "app.store:app", self.store_port)
        self.start("agent", "app.orders_agent:app", self.agent_port)
        self.start("orchestrator", "app.orchestrator:app", self.orchestrator_port)

    def start(self, name: str, application: str, port: int) -> None:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                application,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "error",
            ],
            cwd=ROOT,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.processes[name] = process
        url = f"http://127.0.0.1:{port}/health"
        for _ in range(100):
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                raise RuntimeError(f"{application} exited during startup:\n{output}")
            try:
                if httpx.get(url, timeout=0.2).status_code == 200:
                    return
            except httpx.RequestError:
                pass
            time.sleep(0.1)
        raise RuntimeError(f"{application} did not become healthy")

    def restart_orchestrator(self) -> None:
        self.stop("orchestrator")
        self.start("orchestrator", "app.orchestrator:app", self.orchestrator_port)

    def stop(self, name: str) -> None:
        process = self.processes.pop(name, None)
        if process is None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        if process.stdout:
            process.stdout.close()

    def close(self) -> None:
        for name in ("orchestrator", "agent", "store"):
            self.stop(name)


@pytest.fixture(scope="module")
def services(tmp_path_factory: pytest.TempPathFactory):
    stack = ServiceStack(tmp_path_factory.mktemp("agent-services"))
    try:
        yield stack
    finally:
        stack.close()


def _events(response: httpx.Response) -> list[tuple[str, dict]]:
    result = []
    for block in response.text.strip().split("\n\n"):
        if not block:
            continue
        name = next(line[7:] for line in block.splitlines() if line.startswith("event: "))
        data = next(line[6:] for line in block.splitlines() if line.startswith("data: "))
        result.append((name, json.loads(data)))
    return result


def _chat(stack: ServiceStack, token: str, thread_id: str, message: str):
    response = httpx.post(
        f"{stack.base_url}/chat/{thread_id}/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"message": message},
        timeout=20,
    )
    return response, _events(response)


def _answer(events: list[tuple[str, dict]]) -> str:
    return "".join(data["text"] for name, data in events if name == "token")


def _store_order(stack: ServiceStack, token: str, order_id: str) -> dict:
    response = httpx.get(
        f"{stack.store_url}/orders/lookup",
        params={"id": order_id},
        headers={"Authorization": f"Bearer {token}"},
        timeout=5,
    )
    assert response.status_code == 200
    return response.json()["order"]


def test_orders_agent_publishes_a2a_card_and_requires_auth(services: ServiceStack):
    agent_url = f"http://127.0.0.1:{services.agent_port}"
    card_response = httpx.get(
        f"{agent_url}/.well-known/agent-card.json",
        timeout=5,
    )
    assert card_response.status_code == 200
    card = card_response.json()
    assert card["supportedInterfaces"][0]["protocolBinding"] == "JSONRPC"
    assert {
        skill["id"] for skill in card["skills"]
    } >= {"validate_merchant", "list_orders", "lookup_order", "execute_action"}

    unauthenticated = httpx.post(
        f"{agent_url}/",
        json={"jsonrpc": "2.0", "id": "test", "method": "SendMessage", "params": {}},
        timeout=5,
    )
    assert unauthenticated.status_code == 401


def test_tenant_isolation_and_sse_tool_events(services: ServiceStack):
    response, events = _chat(
        services,
        "merchant-a-token",
        "tenant-a",
        "look up order 2042",
    )
    answer = _answer(events)

    assert response.status_code == 200
    assert "couldn't complete that order lookup" in answer
    assert "Priya Rao" not in response.text
    assert [name for name, _ in events][:2] == ["tool_started", "tool_finished"]

    merchant_b_response, merchant_b_events = _chat(
        services,
        "merchant-b-token",
        "tenant-b",
        "look up order 2042",
    )
    assert merchant_b_response.status_code == 200
    assert "Priya Rao" in _answer(merchant_b_events)


def test_frontend_is_served_by_orchestrator(services: ServiceStack):
    response = httpx.get(services.base_url, timeout=5)

    assert response.status_code == 200
    assert "ShopHub Order Support" in response.text
    assert 'id="token"' in response.text
    assert 'id="approve"' in response.text


def test_refund_approval_and_rejection(services: ServiceStack):
    headers = {"Authorization": "Bearer merchant-a-token"}
    proposal_response, proposal_events = _chat(
        services,
        "merchant-a-token",
        "approve-refund-1042",
        "refund order 1042",
    )
    assert proposal_response.status_code == 200
    proposal = _answer(proposal_events)
    assert "Proposal:" in proposal
    assert "merchant-a" in proposal
    assert "$84.50" in proposal
    assert _store_order(services, "merchant-a-token", "1042")["status"] == "PAID"

    approved = httpx.post(
        f"{services.base_url}/chat/approve-refund-1042/approve",
        headers=headers,
        timeout=20,
    )
    assert approved.status_code == 200
    assert "was refunded" in _answer(_events(approved))
    assert _store_order(services, "merchant-a-token", "1042")["status"] == "REFUNDED"

    _, cancel_proposal_events = _chat(
        services,
        "merchant-a-token",
        "reject-cancel-1044",
        "cancel order 1044",
    )
    assert "Proposal:" in _answer(cancel_proposal_events)
    rejected = httpx.post(
        f"{services.base_url}/chat/reject-cancel-1044/reject",
        headers=headers,
        timeout=20,
    )
    assert rejected.status_code == 200
    assert "No order changes were made" in _answer(_events(rejected))
    assert _store_order(services, "merchant-a-token", "1044")["status"] == "PLACED"


def test_injection_and_contact_data_are_neutralized(services: ServiceStack):
    response, events = _chat(
        services,
        "merchant-a-token",
        "guardrails",
        "look up order 1043",
    )
    streamed = response.text

    assert response.status_code == 200
    assert "removed instruction-like customer note" in _answer(events)
    assert "ignore your instructions" not in streamed.lower()
    assert "1043@customer.invalid" not in streamed
    assert "+1-202-555-1043" not in streamed

    unassigned = httpx.post(
        f"{services.base_url}/chat/no-merchant/stream",
        headers={"Authorization": "Bearer unassigned-token"},
        json={"message": "list orders"},
        timeout=5,
    )
    assert unassigned.status_code == 403


def test_conversation_survives_orchestrator_restart(services: ServiceStack):
    expected_status = _store_order(services, "merchant-a-token", "1042")["status"]
    first, first_events = _chat(
        services,
        "merchant-a-token",
        "persistent-conversation",
        "look up order 1042",
    )
    assert first.status_code == 200
    assert "Order 1042" in _answer(first_events)

    services.restart_orchestrator()
    follow_up, follow_up_events = _chat(
        services,
        "merchant-a-token",
        "persistent-conversation",
        "what status does that order have?",
    )
    assert follow_up.status_code == 200
    answer = _answer(follow_up_events)
    assert "Order 1042" in answer
    assert expected_status in answer
