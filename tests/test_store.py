from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from app.store import ORDERS, app


@pytest.fixture
def client():
    original_orders = deepcopy(ORDERS)
    with TestClient(app) as test_client:
        yield test_client
    ORDERS.clear()
    ORDERS.update(original_orders)


def headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_seeded_orders_are_isolated_by_merchant(client: TestClient):
    merchant_a = client.get("/orders", headers=headers("merchant-a-token"))
    merchant_b = client.get("/orders", headers=headers("merchant-b-token"))

    assert merchant_a.status_code == merchant_b.status_code == 200
    assert len(merchant_a.json()) >= 6
    assert len(merchant_b.json()) >= 6
    assert {order["merchant"] for order in merchant_a.json()} == {"merchant-a"}
    assert {order["merchant"] for order in merchant_b.json()} == {"merchant-b"}


def test_foreign_lookup_uses_legacy_not_found_envelope(client: TestClient):
    response = client.get(
        "/orders/lookup?id=2042",
        headers=headers("merchant-a-token"),
    )

    assert response.status_code == 200
    assert response.json() == {"status": False, "message": "Order not found"}


def test_unassigned_valid_token_fails_closed(client: TestClient):
    assert client.get("/auth/me", headers=headers("unassigned-token")).json() == {
        "user": "staff-unassigned",
        "merchant": None,
    }
    assert client.get("/orders", headers=headers("unassigned-token")).status_code == 403


def test_action_endpoints_enforce_transitions_and_tenant_scope(client: TestClient):
    foreign = client.post(
        "/orders/refund",
        headers=headers("merchant-a-token"),
        json={"id": "2042"},
    )
    invalid_state = client.post(
        "/orders/cancel",
        headers=headers("merchant-a-token"),
        json={"id": "1045"},
    )
    valid = client.post(
        "/orders/cancel",
        headers=headers("merchant-a-token"),
        json={"id": "1044"},
    )

    assert foreign.status_code == 404
    assert invalid_state.status_code == 409
    assert valid.status_code == 200
    assert valid.json()["status"] == "CANCELLED"
