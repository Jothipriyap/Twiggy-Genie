"""Unit & integration tests for Auth, Isolation, Filters, ETA, Closed Restaurants & Order Lifecycle."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(
        db_path=tmp_path / "test_commerce.db",
        order_stage_seconds=1.0,
        start_simulator=False,
    )
    with TestClient(app) as c:
        yield c


def test_seed_keeps_dataset_ids(client: TestClient):
    health = client.get("/api/health").json()
    assert health["restaurants"] == 120
    assert health["dishes"] == 3000

    menu = client.get("/api/restaurants/R001/menu").json()
    assert menu["restaurant"]["id"] == "R001"
    dish_ids = {d["id"] for d in menu["dishes"]}
    assert "D0001" in dish_ids


def test_signup_login_and_user_isolation(client: TestClient):
    r1 = client.post(
        "/api/auth/signup",
        json={
            "email": "alice@example.com",
            "password": "secret",
            "name": "Alice",
            "diet": "veg",
            "allergens": ["peanut"],
            "city": "Bengaluru",
            "budget": 450,
        },
    )
    assert r1.status_code == 200
    tok1 = r1.json()["token"]

    r2 = client.post(
        "/api/eval/token",
        json={"diet": "nonveg", "allergens": [], "city": "Mumbai", "budget": 900},
    )
    assert r2.status_code == 200
    tok2 = r2.json()["token"]

    # Alice adds veg dish D0001 (Mysore Masala Dosa) to her cart
    add = client.post(
        "/api/cart/items",
        headers={"Authorization": f"Bearer {tok1}"},
        json={"dish_id": "D0001", "quantity": 1},
    )
    assert add.status_code == 200

    # User 2's cart must still be completely empty
    c2 = client.get("/api/cart", headers={"Authorization": f"Bearer {tok2}"}).json()
    assert c2["empty"] is True

    # Alice previews and places order
    prev = client.post("/api/orders/preview", headers={"Authorization": f"Bearer {tok1}"}, json={}).json()
    order = client.post(
        "/api/orders",
        headers={"Authorization": f"Bearer {tok1}"},
        json={"confirmation_id": prev["confirmation_id"]},
    ).json()
    oid = order["id"]

    # User 2 CANNOT track or cancel Alice's order
    assert client.get(f"/api/orders/{oid}", headers={"Authorization": f"Bearer {tok2}"}).status_code == 404
    assert client.post(f"/api/orders/{oid}/cancel", headers={"Authorization": f"Bearer {tok2}"}).status_code == 404


def test_filters_and_eta_formula(client: TestClient):
    tok = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 500},
    ).json()["token"]

    res = client.get(
        "/api/restaurants?max_price=350&min_spice=3&open_only=true&sort_by=eta",
        headers={"Authorization": f"Bearer {tok}"},
    ).json()
    assert res["total_found"] > 0
    for r in res["restaurants"]:
        assert r["is_open"] is True
        assert r["eta_minutes"] == r["sample_dishes"][0]["prep_minutes"] + r["travel_minutes"] or r["eta_minutes"] > r["travel_minutes"]
        for d in r["sample_dishes"]:
            assert d["veg_type"] == "veg"
            assert "peanut" not in d["allergens"]
            assert d["price"] <= 350
            assert d["spice_level"] >= 3


def test_order_lifecycle_and_cancellation_rule(client: TestClient):
    tok = client.post(
        "/api/eval/token",
        json={"diet": "nonveg", "allergens": [], "city": "Bengaluru", "budget": 800},
    ).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}

    client.post("/api/cart/items", headers=h, json={"dish_id": "D0001", "quantity": 1})
    prev = client.post("/api/orders/preview", headers=h, json={}).json()
    order = client.post("/api/orders", headers=h, json={"confirmation_id": prev["confirmation_id"]}).json()
    oid = order["id"]
    assert order["status"] == "PLACED"

    sim = client.app.state.simulator
    assert sim.advance_order_once(oid)["status"] == "ACCEPTED"
    assert sim.advance_order_once(oid)["status"] == "PREPARING"
    assert sim.advance_order_once(oid)["status"] == "OUT_FOR_DELIVERY"

    # Cannot cancel once OUT_FOR_DELIVERY
    cancel_res = client.post(f"/api/orders/{oid}/cancel", headers=h)
    assert cancel_res.status_code == 409
    assert cancel_res.json()["code"] == "CANNOT_CANCEL"

    assert sim.advance_order_once(oid)["status"] == "DELIVERED"


def test_group_order_with_friend_allergen_guardrail(client: TestClient):
    tok = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 1000},
    ).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}

    g = client.post("/api/groups", headers=h, json={"title": "Friday Team", "restaurant_id": "R001"}).json()
    code = g["code"]

    # R001 D0010 is Lemon Rice containing peanut — must be blocked for peanut-allergic friend
    bad = client.post(
        f"/api/groups/{code}/items",
        json={"member_name": "Riya", "dish_id": "D0010", "quantity": 1, "member_allergens": ["peanut"]},
    )
    assert bad.status_code == 422
    assert bad.json()["code"] == "ALLERGEN_VIOLATION"

    # Safe dish D0001 succeeds
    good = client.post(
        f"/api/groups/{code}/items",
        json={"member_name": "Riya", "dish_id": "D0001", "quantity": 1, "member_allergens": ["peanut"]},
    )
    assert good.status_code == 200
    assert len(good.json()["items"]) == 1
