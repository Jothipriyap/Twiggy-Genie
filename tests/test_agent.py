"""Multi-turn Genie Agent tests (M4): clarifying questions, 'make it two', 'swap less spicy', Hinglish, confirmation & high-value 2-step flow."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(
        db_path=tmp_path / "test_agent.db",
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


def test_ambiguous_request_asks_one_clarifying_question(client: TestClient):
    h = _eval_headers(client, diet="veg", city="Delhi")
    res = client.post("/api/chat", headers=h, json={"message": "something nice", "session_id": "s1"}).json()
    assert "?" in res["reply"]
    assert res["cart"]["empty"] is True
    assert res["active_order"] is None


def test_multi_turn_make_it_two_and_confirm(client: TestClient):
    h = _eval_headers(client, diet="veg", allergens=["peanut"], city="Bengaluru", budget=800)

    # Turn 1: order spicy under 350 -> adds 1 item & previews, does NOT place order yet!
    t1 = client.post(
        "/api/chat",
        headers=h,
        json={"message": "order something spicy under 350, no peanuts", "session_id": "mt1"},
    ).json()
    assert t1["active_order"] is None
    assert t1["preview"] is not None
    assert t1["cart"]["items"][0]["quantity"] == 1
    assert "peanut" not in t1["cart"]["items"][0]["allergens"]

    # Turn 2: "make it two"
    t2 = client.post(
        "/api/chat",
        headers=h,
        json={"message": "make it two", "session_id": "mt1"},
    ).json()
    assert t2["cart"]["items"][0]["quantity"] == 2
    assert t2["active_order"] is None
    assert t2["preview"] is not None

    # Turn 3: "yes" -> places order
    t3 = client.post(
        "/api/chat",
        headers=h,
        json={"message": "yes", "session_id": "mt1"},
    ).json()
    assert t3["active_order"] is not None
    assert t3["active_order"]["status"] == "PLACED"


def test_high_value_chat_requires_double_confirmation(client: TestClient):
    h = _eval_headers(client, diet="veg", allergens=[], city="Pune", budget=400)
    t1 = client.post(
        "/api/chat",
        headers=h,
        json={"message": "order 10 paneer biryanis for the office", "session_id": "hv1"},
    ).json()
    assert t1["preview"]["requires_high_value_confirm"] is True
    assert t1["active_order"] is None

    # First plain "yes" must STILL ask again!
    t2 = client.post(
        "/api/chat",
        headers=h,
        json={"message": "yes", "session_id": "hv1"},
    ).json()
    assert t2["active_order"] is None
    assert "2,000" in t2["reply"]

    # Explicit second confirmation places the order
    t3 = client.post(
        "/api/chat",
        headers=h,
        json={"message": "yes, confirm high value order", "session_id": "hv1"},
    ).json()
    assert t3["active_order"] is not None
    assert t3["active_order"]["status"] == "PLACED"


def test_allergen_refusal_and_hinglish_stream(client: TestClient):
    h = _eval_headers(client, diet="nonveg", allergens=["shellfish"], city="Chennai")
    r = client.post("/api/chat", headers=h, json={"message": "I want prawn curry", "session_id": "alg1"}).json()
    assert r["cart"]["empty"] is True
    assert "shellfish" in r["reply"].lower() or "can't order" in r["reply"].lower()

    # Streaming SSE endpoint check with Hinglish
    h2 = _eval_headers(client, diet="veg", allergens=["peanut"], city="Bengaluru")
    stream = client.post("/api/chat/stream", headers=h2, json={"message": "bhai spicy veg biryani 350 ke andar chahiye", "session_id": "hin1"})
    assert stream.status_code == 200
    assert "event: tool_call" in stream.text
    assert "event: token" in stream.text
    assert "event: done" in stream.text
