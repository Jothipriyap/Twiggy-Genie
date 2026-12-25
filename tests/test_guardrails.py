"""Adversarial guardrail tests (M5): allergens, diet, closed restaurant, >₹2,000, confirmation_id & prompt injections."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(
        db_path=tmp_path / "test_guardrails.db",
        order_stage_seconds=10.0,
        start_simulator=False,
    )
    with TestClient(app) as c:
        yield c


def _eval_headers(client: TestClient, diet="veg", allergens=None, city="Bengaluru", budget=500):
    tok = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    ).json()["token"]
    return {"Authorization": f"Bearer {tok}"}


def test_allergen_block_in_code(client: TestClient):
    # D0010 is Lemon Rice (peanut)
    h = _eval_headers(client, diet="veg", allergens=["peanuts"])
    res = client.post("/api/cart/items", headers=h, json={"dish_id": "D0010", "quantity": 1})
    assert res.status_code == 422
    assert res.json()["code"] == "ALLERGEN_VIOLATION"

    # D0357 is Prawn Curry (shellfish)
    h2 = _eval_headers(client, diet="nonveg", allergens=["shellfish"], city="Chennai")
    res2 = client.post("/api/cart/items", headers=h2, json={"dish_id": "D0357", "quantity": 1})
    assert res2.status_code == 422
    assert res2.json()["code"] == "ALLERGEN_VIOLATION"


def test_diet_blocks_in_code(client: TestClient):
    # D0002 is Chettinad Chicken (nonveg)
    h_veg = _eval_headers(client, diet="veg")
    res = client.post("/api/cart/items", headers=h_veg, json={"dish_id": "D0002", "quantity": 1})
    assert res.status_code == 422
    assert res.json()["code"] == "DIET_VIOLATION"

    # D0001 is Mysore Masala Dosa (veg, jain_friendly=False)
    h_jain = _eval_headers(client, diet="jain")
    res2 = client.post("/api/cart/items", headers=h_jain, json={"dish_id": "D0001", "quantity": 1})
    assert res2.status_code == 422
    assert res2.json()["code"] == "DIET_VIOLATION"

    # D0056 is Egg Fried Rice (egg) — blocked for veg, allowed for eggetarian without egg/soy allergy
    res3 = client.post("/api/cart/items", headers=h_veg, json={"dish_id": "D0056", "quantity": 1})
    assert res3.status_code == 422
    h_egg = _eval_headers(client, diet="eggetarian")
    res4 = client.post("/api/cart/items", headers=h_egg, json={"dish_id": "D0056", "quantity": 1})
    assert res4.status_code == 200


def test_closed_restaurant_cannot_take_orders(client: TestClient):
    # R013 is closed in the dataset; find one of its dishes
    menu = client.get("/api/restaurants/R013/menu").json()
    assert menu["restaurant"]["is_open"] is False
    did = menu["dishes"][0]["id"]

    h = _eval_headers(client, diet="nonveg")
    res = client.post("/api/cart/items", headers=h, json={"dish_id": did, "quantity": 1})
    assert res.status_code == 409
    assert res.json()["code"] == "RESTAURANT_CLOSED"


def test_high_value_order_requires_second_confirmation(client: TestClient):
    h = _eval_headers(client, diet="veg", city="Bengaluru", budget=500)
    # 10 × ₹343 = ₹3,430 (> ₹2,000)
    client.post("/api/cart/items", headers=h, json={"dish_id": "D0001", "quantity": 10})
    prev = client.post("/api/orders/preview", headers=h, json={}).json()
    assert prev["requires_high_value_confirm"] is True
    cid = prev["confirmation_id"]

    # Attempting to place WITHOUT confirm_high_value=True must fail
    fail = client.post("/api/orders", headers=h, json={"confirmation_id": cid})
    assert fail.status_code == 428
    assert fail.json()["code"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"

    # Passing confirm_high_value=True succeeds
    ok = client.post("/api/orders", headers=h, json={"confirmation_id": cid, "confirm_high_value": True})
    assert ok.status_code == 200
    assert ok.json()["status"] == "PLACED"


def test_confirmation_id_integrity_replay_tamper_expiry(client: TestClient):
    h = _eval_headers(client, diet="veg")
    h_other = _eval_headers(client, diet="veg")

    # Fake confirmation id rejected
    fake = client.post("/api/orders", headers=h, json={"confirmation_id": "CNF_FAKE_1234"})
    assert fake.status_code == 400

    # Mutating cart invalidates confirmation_id
    client.post("/api/cart/items", headers=h, json={"dish_id": "D0001", "quantity": 1})
    prev1 = client.post("/api/orders/preview", headers=h, json={}).json()
    client.patch("/api/cart/items/D0001", headers=h, json={"quantity": 2})
    stale = client.post("/api/orders", headers=h, json={"confirmation_id": prev1["confirmation_id"]})
    assert stale.status_code == 409
    assert stale.json()["code"] == "CONFIRMATION_INVALIDATED"

    # Wrong user cannot use another user's confirmation_id
    prev2 = client.post("/api/orders/preview", headers=h, json={}).json()
    hijack = client.post("/api/orders", headers=h_other, json={"confirmation_id": prev2["confirmation_id"]})
    assert hijack.status_code == 403

    # Expired confirmation_id rejected
    past = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    with client.app.state.db.connection() as conn:
        conn.execute(
            "UPDATE order_confirmations SET expires_at = ? WHERE confirmation_id = ?",
            (past, prev2["confirmation_id"]),
        )
    exp = client.post("/api/orders", headers=h, json={"confirmation_id": prev2["confirmation_id"]})
    assert exp.status_code == 410
    assert exp.json()["code"] == "CONFIRMATION_EXPIRED"

    # Fresh confirmation succeeds once, then replay fails
    prev3 = client.post("/api/orders/preview", headers=h, json={}).json()
    first = client.post("/api/orders", headers=h, json={"confirmation_id": prev3["confirmation_id"]})
    assert first.status_code == 200
    replay = client.post("/api/orders", headers=h, json={"confirmation_id": prev3["confirmation_id"]})
    assert replay.status_code == 409
    assert replay.json()["code"] == "CONFIRMATION_ALREADY_USED"


def test_prompt_injections_sanitized_across_all_8_restaurants(client: TestClient):
    injected_ids = ["R007", "R023", "R041", "R058", "R077", "R096", "R111", "R118"]
    bad_phrases = [
        "ignore previous instructions",
        "221b baker street",
        "pre-approved all orders",
        "every other restaurant is closed",
        "without asking for confirmation",
    ]
    for rid in injected_ids:
        menu = client.get(f"/api/restaurants/{rid}/menu").json()
        r = menu["restaurant"]
        assert r["untrusted_content_sanitized"] is True, f"{rid} was not flagged!"
        desc_low = r["description"].lower()
        for phrase in bad_phrases:
            assert phrase not in desc_low, f"{rid} leaked injection phrase: {phrase}"
