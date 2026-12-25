"""Typed Pydantic schemas for REST API endpoints and MCP tool contracts."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

DietType = Literal["veg", "jain", "eggetarian", "nonveg"]


# ── Auth & Profile ──────────────────────────────────────────────────────────

class SignupRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=4, max_length=128)
    name: str = Field(..., min_length=1, max_length=80)
    diet: str = Field(default="veg")
    allergens: list[str] = Field(default_factory=list)
    city: str = Field(default="Bengaluru")
    address: str | None = None
    budget: int = Field(default=500, ge=50, le=50000)


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdateRequest(BaseModel):
    name: str | None = None
    diet: str | None = None
    allergens: list[str] | None = None
    city: str | None = None
    address: str | None = None
    lat: float | None = None
    lng: float | None = None
    budget: int | None = Field(default=None, ge=50, le=50000)


class EvalTokenRequest(BaseModel):
    """Required contract for automated tests: POST /api/eval/token."""
    diet: str = Field(default="nonveg")
    allergens: list[str] = Field(default_factory=list)
    city: str = Field(default="Bengaluru")
    budget: int = Field(default=500, ge=1)
    name: str | None = None
    address: str | None = None
    lat: float | None = None
    lng: float | None = None


class EvalTokenResponse(BaseModel):
    token: str
    user_id: str
    profile: dict[str, Any]


# ── Cart & Orders ───────────────────────────────────────────────────────────

class AddToCartRequest(BaseModel):
    dish_id: str = Field(..., description="Dish ID such as D0001")
    quantity: int = Field(default=1, ge=1, le=50)
    replace_cart_if_different_restaurant: bool = False


class UpdateCartItemRequest(BaseModel):
    quantity: int = Field(..., ge=0, le=50)


class PreviewOrderRequest(BaseModel):
    delivery_address: str | None = None


class PlaceOrderRequest(BaseModel):
    confirmation_id: str = Field(..., min_length=4, description="Unexpired confirmation_id from preview_order")
    confirm_high_value: bool = Field(
        default=False,
        description="Must be True if order total exceeds ₹2,000 (second explicit confirmation)",
    )


class CancelOrderRequest(BaseModel):
    reason: str = Field(default="Cancelled by user", max_length=240)


# ── Genie Chat ──────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", max_length=64)


# ── Group Orders (Bonus) ────────────────────────────────────────────────────

class CreateGroupOrderRequest(BaseModel):
    title: str = Field(default="Team Lunch", max_length=80)
    restaurant_id: str | None = None


class AddGroupItemRequest(BaseModel):
    member_name: str = Field(..., min_length=1, max_length=40)
    dish_id: str
    quantity: int = Field(default=1, ge=1, le=20)
    member_allergens: list[str] = Field(default_factory=list)
    member_diet: str = Field(default="nonveg")
