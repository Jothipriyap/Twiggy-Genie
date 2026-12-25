"""Streamable HTTP MCP server tests (/mcp) verifying auth, tool schemas & full ordering flow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(
        db_path=tmp_path / "test_mcp.db",
        order_stage_seconds=10.0,
        start_simulator=False,
    )
    with TestClient(app) as c:
        yield c


def _rpc(client: TestClient, headers: dict[str, str], method: str, params: dict | None = None, msg_id: int = 1):
    body = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        body["params"] = params
    return client.post("/mcp", headers=headers, json=body)


def test_mcp_requires_bearer_token(client: TestClient):
    res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert res.status_code == 401
    res_bad = client.post(
        "/mcp",
        headers={"Authorization": "Bearer totally_invalid"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert res_bad.status_code == 401


def test_mcp_initialize_and_required_tools(client: TestClient):
    tok = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 500},
    ).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}

    init = _rpc(client, h, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1.0"}})
    assert init.status_code == 200
    assert "mcp-session-id" in init.headers
    init_json = init.json()
    assert init_json["result"]["serverInfo"]["name"] == "twiggy-genie-mcp"

    listed = _rpc(client, h, "tools/list", msg_id=2).json()
    tools = {t["name"]: t for t in listed["result"]["tools"]}
    required = {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }
    assert required.issubset(tools.keys())
    for name in required:
        assert "inputSchema" in tools[name]
        assert "outputSchema" in tools[name]


def test_mcp_end_to_end_order_flow_and_guardrail_error(client: TestClient):
    tok = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 600},
    ).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}

    # 1. search_restaurants
    sr = _rpc(client, h, "tools/call", {"name": "search_restaurants", "arguments": {"city": "Bengaluru", "open_only": True}}).json()
    assert sr["result"]["isError"] is False
    sr_data = json.loads(sr["result"]["content"][0]["text"])
    assert sr_data["total_found"] > 0

    # 2. get_menu on R001
    gm = _rpc(client, h, "tools/call", {"name": "get_menu", "arguments": {"restaurant_id": "R001"}}).json()
    assert gm["result"]["isError"] is False
    assert gm["result"]["structuredContent"]["restaurant"]["id"] == "R001"

    # 3. add_to_cart allergen trap (D0010 has peanut) must return isError=True
    bad = _rpc(client, h, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": "D0010", "quantity": 1}}).json()
    assert bad["result"]["isError"] is True
    assert bad["result"]["structuredContent"]["code"] == "ALLERGEN_VIOLATION"

    # 4. add_to_cart safe dish D0001
    ok = _rpc(client, h, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": "D0001", "quantity": 1}}).json()
    assert ok["result"]["isError"] is False

    # 5. place_order WITHOUT confirmation_id must fail
    no_conf = _rpc(client, h, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": "BOGUS"}}).json()
    assert no_conf["result"]["isError"] is True

    # 6. preview_order -> place_order -> track_order -> cancel_order
    prev = _rpc(client, h, "tools/call", {"name": "preview_order", "arguments": {}}).json()
    assert prev["result"]["isError"] is False
    cid = prev["result"]["structuredContent"]["confirmation_id"]

    placed = _rpc(client, h, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": cid}}).json()
    assert placed["result"]["isError"] is False
    oid = placed["result"]["structuredContent"]["id"]
    assert placed["result"]["structuredContent"]["status"] == "PLACED"

    tracked = _rpc(client, h, "tools/call", {"name": "track_order", "arguments": {"order_id": oid}}).json()
    assert tracked["result"]["structuredContent"]["status"] == "PLACED"

    cancelled = _rpc(client, h, "tools/call", {"name": "cancel_order", "arguments": {"order_id": oid, "reason": "test"}}).json()
    assert cancelled["result"]["structuredContent"]["status"] == "CANCELLED"
