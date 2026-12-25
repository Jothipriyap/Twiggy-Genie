"""Twiggy Genie FastAPI application — Commerce API, Streamable HTTP MCP Server, Genie Agent & Web UI."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agent import GenieAgent, detect_llm_provider
from app.config import CANONICAL_CITIES, DATABASE_PATH, DATASET_DIR, HIGH_VALUE_THRESHOLD_INR, ORDER_STAGE_SECONDS
from app.db import Database
from app.guardrails import GuardrailViolation
from app.mcp_server import MCP_TOOLS, create_mcp_router
from app.models import (
    AddGroupItemRequest,
    AddToCartRequest,
    CancelOrderRequest,
    ChatRequest,
    CreateGroupOrderRequest,
    EvalTokenRequest,
    EvalTokenResponse,
    LoginRequest,
    PlaceOrderRequest,
    PreviewOrderRequest,
    ProfileUpdateRequest,
    SignupRequest,
    UpdateCartItemRequest,
)
from app.security import extract_bearer_token, sanitize_user_public
from app.services import CommerceService, get_time_of_day_context
from app.simulator import OrderSimulator

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    db_path: Path | str | None = None,
    dataset_dir: Path | str | None = None,
    order_stage_seconds: float | None = None,
    start_simulator: bool = True,
) -> FastAPI:
    db = Database(db_path or DATABASE_PATH)
    db.seed_if_needed(dataset_dir or DATASET_DIR)
    simulator = OrderSimulator(db, stage_seconds=order_stage_seconds or ORDER_STAGE_SECONDS)
    service = CommerceService(db, simulator=simulator)
    agent = GenieAgent(db, service)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_simulator:
            simulator.start()
        try:
            yield
        finally:
            await simulator.stop()

    app = FastAPI(
        title="Twiggy Genie API & MCP Server",
        description=(
            "India's AI-first food ordering platform with Commerce API, "
            "per-user Streamable HTTP MCP server (/mcp), and Genie streaming AI agent."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.db = db
    app.state.service = service
    app.state.simulator = simulator
    app.state.agent = agent

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id"],
    )

    @app.exception_handler(GuardrailViolation)
    async def guardrail_exception_handler(request: Request, exc: GuardrailViolation):
        status_map = {
            "INVALID_CREDENTIALS": 401,
            "EMAIL_EXISTS": 409,
            "RESTAURANT_NOT_FOUND": 404,
            "DISH_NOT_FOUND": 404,
            "ORDER_NOT_FOUND": 404,
            "GROUP_NOT_FOUND": 404,
            "ITEM_NOT_IN_CART": 404,
            "RESTAURANT_CLOSED": 409,
            "DIFFERENT_RESTAURANT": 409,
            "CONFIRMATION_REQUIRED": 400,
            "INVALID_CONFIRMATION_ID": 400,
            "CONFIRMATION_USER_MISMATCH": 403,
            "CONFIRMATION_ALREADY_USED": 409,
            "CONFIRMATION_INVALIDATED": 409,
            "CONFIRMATION_EXPIRED": 410,
            "CART_MODIFIED": 409,
            "HIGH_VALUE_CONFIRMATION_REQUIRED": 428,
            "CANNOT_CANCEL": 409,
            "ALREADY_CANCELLED": 409,
            "ALLERGEN_VIOLATION": 422,
            "DIET_VIOLATION": 422,
            "EMPTY_CART": 400,
        }
        return JSONResponse(status_code=status_map.get(exc.code, 400), content=exc.to_dict())

    # Auth dependencies
    def get_current_user(request: Request) -> dict[str, Any]:
        token = extract_bearer_token(request.headers.get("authorization"))
        if not token:
            raise HTTPException(status_code=401, detail="Missing Authorization: Bearer <token>")
        user = service.authenticate_token(token)
        if not user:
            raise HTTPException(status_code=401, detail="Invalid or revoked bearer token")
        return user

    def get_optional_user(request: Request) -> dict[str, Any] | None:
        token = extract_bearer_token(request.headers.get("authorization"))
        if not token:
            return None
        return service.authenticate_token(token)

    # ── Mount MCP Server at /mcp ────────────────────────────────────────────
    app.include_router(create_mcp_router(service))

    # ── Health & Meta ───────────────────────────────────────────────────────
    @app.get("/api/health")
    async def health():
        provider, _, model = detect_llm_provider()
        with db.connection() as conn:
            r_cnt = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
            d_cnt = conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0]
        return {
            "status": "ok",
            "service": "twiggy-genie",
            "version": "1.0.0",
            "restaurants": r_cnt,
            "dishes": d_cnt,
            "cities": CANONICAL_CITIES,
            "mcp_endpoint": "/mcp",
            "mcp_tools": [t["name"] for t in MCP_TOOLS],
            "agent_mode": f"llm:{provider}/{model}" if provider else "deterministic",
            "high_value_threshold_inr": HIGH_VALUE_THRESHOLD_INR,
            "time_context": get_time_of_day_context(),
        }

    # ── Required Automated-Test Contract: POST /api/eval/token ──────────────
    @app.post("/api/eval/token", response_model=EvalTokenResponse)
    async def eval_token(body: EvalTokenRequest):
        return service.create_eval_user_and_token(
            diet=body.diet,
            allergens=body.allergens,
            city=body.city,
            budget=body.budget,
            name=body.name,
            address=body.address,
            lat=body.lat,
            lng=body.lng,
        )

    # ── Auth & Profile (M1) ─────────────────────────────────────────────────
    @app.post("/api/auth/signup")
    async def signup(body: SignupRequest):
        user_pub, token = service.signup(
            email=body.email,
            password=body.password,
            name=body.name,
            diet=body.diet,
            allergens=body.allergens,
            city=body.city,
            address=body.address,
            budget=body.budget,
        )
        return {"token": token, "user": user_pub}

    @app.post("/api/auth/login")
    async def login(body: LoginRequest):
        user_pub, token = service.login(body.email, body.password)
        return {"token": token, "user": user_pub}

    @app.post("/api/auth/logout")
    async def logout(request: Request):
        token = extract_bearer_token(request.headers.get("authorization"))
        if token:
            service.revoke_token(token)
        return {"ok": True}

    @app.get("/api/profile")
    async def get_profile(user: dict[str, Any] = Depends(get_current_user)):
        return {
            "user": sanitize_user_public(user),
            "preferences": service.get_user_preferences(user),
        }

    @app.put("/api/profile")
    async def update_profile(body: ProfileUpdateRequest, user: dict[str, Any] = Depends(get_current_user)):
        updated = service.update_profile(user, body.model_dump(exclude_none=True))
        return {"user": updated}

    # ── Restaurants & Menus (M2) ────────────────────────────────────────────
    @app.get("/api/restaurants")
    async def list_restaurants(
        query: str | None = Query(default=None),
        city: str | None = Query(default=None),
        cuisine: str | None = Query(default=None),
        diet: str | None = Query(default=None),
        veg_only: bool = Query(default=False),
        jain_only: bool = Query(default=False),
        max_price: int | None = Query(default=None, ge=1),
        min_rating: float | None = Query(default=None, ge=0, le=5),
        max_eta_minutes: int | None = Query(default=None, ge=1),
        min_spice: int | None = Query(default=None, ge=0, le=5),
        max_spice: int | None = Query(default=None, ge=0, le=5),
        open_only: bool = Query(default=False),
        sort_by: str = Query(default="rating"),
        limit: int = Query(default=20, ge=1, le=120),
        user: dict[str, Any] | None = Depends(get_optional_user),
    ):
        return service.search_restaurants(
            user=user,
            query=query,
            city=city,
            cuisine=cuisine,
            diet=diet,
            veg_only=veg_only,
            jain_only=jain_only,
            max_price=max_price,
            min_rating=min_rating,
            max_eta_minutes=max_eta_minutes,
            min_spice=min_spice,
            max_spice=max_spice,
            open_only=open_only,
            sort_by=sort_by,
            limit=limit,
        )

    @app.get("/api/restaurants/{restaurant_id}/menu")
    async def get_menu(
        restaurant_id: str,
        diet: str | None = Query(default=None),
        max_price: int | None = Query(default=None, ge=1),
        min_spice: int | None = Query(default=None, ge=0, le=5),
        max_spice: int | None = Query(default=None, ge=0, le=5),
        safe_only: bool = Query(default=False),
        user: dict[str, Any] | None = Depends(get_optional_user),
    ):
        return service.get_menu(
            restaurant_id=restaurant_id,
            user=user,
            diet=diet,
            max_price=max_price,
            min_spice=min_spice,
            max_spice=max_spice,
            safe_only=safe_only,
        )

    # ── Cart (M2 + M5) ──────────────────────────────────────────────────────
    @app.get("/api/cart")
    async def get_cart(user: dict[str, Any] = Depends(get_current_user)):
        return service.view_cart(user)

    @app.post("/api/cart/items")
    async def add_cart_item(body: AddToCartRequest, user: dict[str, Any] = Depends(get_current_user)):
        return service.add_to_cart(
            user=user,
            dish_id=body.dish_id,
            quantity=body.quantity,
            replace_cart_if_different_restaurant=body.replace_cart_if_different_restaurant,
        )

    @app.patch("/api/cart/items/{dish_id}")
    async def patch_cart_item(dish_id: str, body: UpdateCartItemRequest, user: dict[str, Any] = Depends(get_current_user)):
        return service.update_cart_item(user=user, dish_id=dish_id, quantity=body.quantity)

    @app.delete("/api/cart/items/{dish_id}")
    async def delete_cart_item(dish_id: str, user: dict[str, Any] = Depends(get_current_user)):
        return service.remove_from_cart(user=user, dish_id=dish_id)

    @app.delete("/api/cart")
    async def empty_cart(user: dict[str, Any] = Depends(get_current_user)):
        return service.clear_cart(user=user)

    # ── Orders + SSE Live Tracking (M2 + G3) ────────────────────────────────
    @app.post("/api/orders/preview")
    async def preview_order(body: PreviewOrderRequest | None = None, user: dict[str, Any] = Depends(get_current_user)):
        addr = body.delivery_address if body else None
        return service.preview_order(user=user, delivery_address=addr)

    @app.post("/api/orders")
    async def create_order(body: PlaceOrderRequest, user: dict[str, Any] = Depends(get_current_user)):
        return service.place_order(
            user=user,
            confirmation_id=body.confirmation_id,
            confirm_high_value=body.confirm_high_value,
        )

    @app.get("/api/orders")
    async def list_orders(limit: int = Query(default=20, ge=1, le=50), user: dict[str, Any] = Depends(get_current_user)):
        orders = service.list_orders(user=user, limit=limit)
        return {"orders": orders, "count": len(orders)}

    @app.get("/api/orders/{order_id}")
    async def get_order(order_id: str, user: dict[str, Any] = Depends(get_current_user)):
        return service.track_order(user=user, order_id=order_id)

    @app.post("/api/orders/{order_id}/cancel")
    async def cancel_order(order_id: str, body: CancelOrderRequest | None = None, user: dict[str, Any] = Depends(get_current_user)):
        reason = body.reason if body else "Cancelled by user"
        return service.cancel_order(user=user, order_id=order_id, reason=reason)

    @app.post("/api/orders/{order_id}/advance")
    async def advance_order(order_id: str, user: dict[str, Any] = Depends(get_current_user)):
        # Ensure user owns this order before allowing manual fast-forward in demo
        service.track_order(user=user, order_id=order_id)
        updated = simulator.advance_order_once(order_id.upper())
        if not updated:
            return service.track_order(user=user, order_id=order_id)
        return service.track_order(user=user, order_id=order_id)

    @app.get("/api/orders/{order_id}/stream")
    async def stream_order_status(order_id: str, request: Request, token: str | None = Query(default=None)):
        # Accept bearer header OR ?token= query param (for native EventSource compatibility)
        raw_token = extract_bearer_token(request.headers.get("authorization")) or token
        user = service.authenticate_token(raw_token or "")
        if not user:
            raise HTTPException(status_code=401, detail="Unauthorized")
        initial = service.track_order(user=user, order_id=order_id)
        oid = initial["id"]
        queue = simulator.subscribe(oid)

        async def event_stream():
            try:
                yield f"event: status\ndata: {json.dumps(initial, ensure_ascii=False)}\n\n"
                if initial["status"] in ("DELIVERED", "CANCELLED"):
                    return
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        update = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: status\ndata: {json.dumps(update, ensure_ascii=False)}\n\n"
                        if update.get("status") in ("DELIVERED", "CANCELLED"):
                            break
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                simulator.unsubscribe(oid, queue)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ── Genie AI Chat (M4 + G1 + G2) ────────────────────────────────────────
    @app.post("/api/chat")
    async def chat(body: ChatRequest, user: dict[str, Any] = Depends(get_current_user)):
        return await agent.run_turn(user=user, message=body.message, session_id=body.session_id)

    @app.post("/api/chat/stream")
    async def chat_stream(body: ChatRequest, user: dict[str, Any] = Depends(get_current_user)):
        async def sse():
            async for ev in agent.stream_turn(user=user, message=body.message, session_id=body.session_id):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ── Group Orders (Bonus B3) ─────────────────────────────────────────────
    @app.post("/api/groups")
    async def create_group(body: CreateGroupOrderRequest, user: dict[str, Any] = Depends(get_current_user)):
        return service.create_group_order(user, title=body.title, restaurant_id=body.restaurant_id)

    @app.get("/api/groups/{code}")
    async def get_group(code: str):
        return service.get_group_order(code)

    @app.post("/api/groups/{code}/items")
    async def add_group_item(code: str, body: AddGroupItemRequest):
        return service.add_group_item(
            code=code,
            member_name=body.member_name,
            dish_id=body.dish_id,
            quantity=body.quantity,
            member_allergens=body.member_allergens,
            member_diet=body.member_diet,
        )

    # ── Frontend Static Assets ──────────────────────────────────────────────
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def serve_index():
        index = STATIC_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return JSONResponse({"service": "twiggy-genie", "status": "ok"})

    return app


app = create_app()
