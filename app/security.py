"""Password hashing, opaque bearer token generation, and FastAPI auth helpers."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password using stdlib scrypt (memory-hard, zero external deps)."""
    if salt is None:
        salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    try:
        algo, salt_hex, hash_hex = stored_hash.split("$", 2)
        if algo != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def generate_token(prefix: str = "twg") -> tuple[str, str]:
    """Generate a high-entropy bearer token and its SHA-256 DB digest."""
    raw = f"{prefix}_{secrets.token_urlsafe(32)}"
    return raw, hash_token(raw)


def hash_token(token: str) -> str:
    """Compute SHA-256 hex digest of a bearer token (never store raw tokens)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def extract_bearer_token(auth_header: str | None) -> str | None:
    """Extract token from an Authorization: Bearer <token> header."""
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def sanitize_user_public(user_row: dict[str, Any]) -> dict[str, Any]:
    """Return user fields safe to send to clients (never password_hash)."""
    return {
        "id": user_row["id"],
        "email": user_row["email"],
        "name": user_row["name"],
        "diet": user_row["diet"],
        "allergens": user_row["allergens"],
        "city": user_row["city"],
        "address": user_row["address"],
        "lat": user_row["lat"],
        "lng": user_row["lng"],
        "budget": user_row["budget"],
        "is_eval": bool(user_row.get("is_eval", 0)),
        "created_at": user_row["created_at"],
    }
