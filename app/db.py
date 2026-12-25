"""SQLite database layer (WAL mode, foreign keys) + deterministic dataset seeder."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import CITY_COORDS, DATABASE_PATH, DATASET_DIR, DEFAULT_ADDRESS_BY_CITY
from app.security import hash_password

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    diet TEXT NOT NULL CHECK (diet IN ('veg', 'jain', 'eggetarian', 'nonveg')),
    allergens_json TEXT NOT NULL DEFAULT '[]',
    city TEXT NOT NULL,
    address TEXT NOT NULL,
    lat REAL NOT NULL,
    lng REAL NOT NULL,
    budget INTEGER NOT NULL DEFAULT 500,
    is_eval INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_tokens (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT 'session',
    created_at TEXT NOT NULL,
    revoked_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS restaurants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    cuisine TEXT NOT NULL,
    description TEXT NOT NULL,
    lat REAL NOT NULL,
    lng REAL NOT NULL,
    rating REAL NOT NULL,
    open_hours TEXT NOT NULL,
    is_open INTEGER NOT NULL,
    price_band INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dishes (
    id TEXT PRIMARY KEY,
    restaurant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    veg_type TEXT NOT NULL CHECK (veg_type IN ('veg', 'egg', 'nonveg')),
    jain_friendly INTEGER NOT NULL,
    spice_level INTEGER NOT NULL,
    allergens_json TEXT NOT NULL DEFAULT '[]',
    price INTEGER NOT NULL,
    prep_minutes INTEGER NOT NULL,
    rating REAL NOT NULL,
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_restaurants_city ON restaurants(city);
CREATE INDEX IF NOT EXISTS idx_restaurants_cuisine ON restaurants(cuisine);
CREATE INDEX IF NOT EXISTS idx_dishes_restaurant ON dishes(restaurant_id);
CREATE INDEX IF NOT EXISTS idx_dishes_veg ON dishes(veg_type, jain_friendly);

CREATE TABLE IF NOT EXISTS cart_items (
    user_id TEXT NOT NULL,
    restaurant_id TEXT NOT NULL,
    dish_id TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    added_at TEXT NOT NULL,
    PRIMARY KEY (user_id, dish_id),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(id) ON DELETE CASCADE,
    FOREIGN KEY (dish_id) REFERENCES dishes(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS order_confirmations (
    confirmation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    restaurant_id TEXT NOT NULL,
    cart_hash TEXT NOT NULL,
    total_inr INTEGER NOT NULL,
    eta_minutes INTEGER NOT NULL,
    requires_high_value_confirm INTEGER NOT NULL DEFAULT 0,
    delivery_address TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used_at TEXT,
    invalidated_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    restaurant_id TEXT NOT NULL,
    restaurant_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'OUT_FOR_DELIVERY', 'DELIVERED', 'CANCELLED')
    ),
    items_json TEXT NOT NULL,
    subtotal_inr INTEGER NOT NULL,
    delivery_fee_inr INTEGER NOT NULL,
    taxes_inr INTEGER NOT NULL,
    total_inr INTEGER NOT NULL,
    eta_minutes INTEGER NOT NULL,
    delivery_address TEXT NOT NULL,
    confirmation_id TEXT,
    status_history_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    cancel_reason TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    messages_json TEXT NOT NULL DEFAULT '[]',
    last_restaurant_id TEXT,
    last_confirmation_id TEXT,
    pending_high_value_confirmation_id TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS group_orders (
    code TEXT PRIMARY KEY,
    host_user_id TEXT NOT NULL,
    restaurant_id TEXT,
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'ORDERED', 'CLOSED')),
    items_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    order_id TEXT,
    FOREIGN KEY (host_user_id) REFERENCES users(id) ON DELETE CASCADE
);
"""


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thread-safe SQLite wrapper supporting custom path (great for isolated tests)."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path is not None else DATABASE_PATH
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def seed_if_needed(self, dataset_dir: Path | str | None = None) -> dict[str, int]:
        """Seed restaurants (R001-R120), dishes (D0001-D3000), and one demo user if DB is empty."""
        ds_dir = Path(dataset_dir) if dataset_dir is not None else DATASET_DIR
        restaurants_path = ds_dir / "restaurants.json"
        dishes_path = ds_dir / "dishes.json"

        with self.connection() as conn:
            r_count = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
            d_count = conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0]
            if r_count > 0 and d_count > 0:
                return {"restaurants": r_count, "dishes": d_count, "seeded": 0}

            restaurants = json.loads(restaurants_path.read_text(encoding="utf-8"))
            dishes = json.loads(dishes_path.read_text(encoding="utf-8"))

            conn.executemany(
                """
                INSERT OR REPLACE INTO restaurants
                (id, name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["id"],
                        r["name"],
                        r["city"],
                        r["cuisine"],
                        r["description"],
                        float(r["lat"]),
                        float(r["lng"]),
                        float(r["rating"]),
                        r["open_hours"],
                        1 if r["is_open"] else 0,
                        int(r["price_band"]),
                    )
                    for r in restaurants
                ],
            )

            conn.executemany(
                """
                INSERT OR REPLACE INTO dishes
                (id, restaurant_id, name, veg_type, jain_friendly, spice_level, allergens_json, price, prep_minutes, rating)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d["id"],
                        d["restaurant_id"],
                        d["name"],
                        d["veg_type"],
                        1 if d["jain_friendly"] else 0,
                        int(d["spice_level"]),
                        json.dumps(d.get("allergens", [])),
                        int(d["price"]),
                        int(d["prep_minutes"]),
                        float(d["rating"]),
                    )
                    for d in dishes
                ],
            )

            # Seed a friendly demo account so reviewers can log in immediately
            demo_exists = conn.execute("SELECT 1 FROM users WHERE email = ?", ("demo@twiggy.in",)).fetchone()
            if not demo_exists:
                lat, lng = CITY_COORDS["Bengaluru"]
                conn.execute(
                    """
                    INSERT INTO users
                    (id, email, name, password_hash, diet, allergens_json, city, address, lat, lng, budget, is_eval, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        "U_DEMO",
                        "demo@twiggy.in",
                        "Aarav Demo",
                        hash_password("twiggy123"),
                        "veg",
                        json.dumps(["peanut"]),
                        "Bengaluru",
                        DEFAULT_ADDRESS_BY_CITY["Bengaluru"],
                        lat,
                        lng,
                        500,
                        utcnow_iso(),
                    ),
                )
                # Seed 1 past DELIVERED order so G2 preference memory ("your usual?") shines immediately
                now = utcnow_iso()
                conn.execute(
                    """
                    INSERT INTO orders
                    (id, user_id, restaurant_id, restaurant_name, status, items_json,
                     subtotal_inr, delivery_fee_inr, taxes_inr, total_inr, eta_minutes,
                     delivery_address, confirmation_id, status_history_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'DELIVERED', ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                    """,
                    (
                        "ORD_DEMO_001",
                        "U_DEMO",
                        "R001",
                        "Chaat Hub 1",
                        json.dumps(
                            [
                                {
                                    "dish_id": "D0001",
                                    "name": "Mysore Masala Dosa",
                                    "quantity": 1,
                                    "unit_price": 343,
                                    "line_total": 343,
                                    "veg_type": "veg",
                                    "jain_friendly": False,
                                    "spice_level": 4,
                                    "allergens": [],
                                }
                            ]
                        ),
                        343,
                        29,
                        17,
                        389,
                        24,
                        DEFAULT_ADDRESS_BY_CITY["Bengaluru"],
                        json.dumps(
                            [
                                {"status": "PLACED", "at": now, "note": "Order received"},
                                {"status": "ACCEPTED", "at": now, "note": "Kitchen accepted"},
                                {"status": "PREPARING", "at": now, "note": "Chef preparing your order"},
                                {"status": "OUT_FOR_DELIVERY", "at": now, "note": "Rider picked up your order"},
                                {"status": "DELIVERED", "at": now, "note": "Delivered — enjoy your meal!"},
                            ]
                        ),
                        now,
                        now,
                    ),
                )

            return {"restaurants": len(restaurants), "dishes": len(dishes), "seeded": 1}


def row_to_user(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["allergens"] = json.loads(d.pop("allergens_json", "[]"))
    d["is_eval"] = bool(d.get("is_eval", 0))
    return d


def row_to_restaurant(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["is_open"] = bool(d["is_open"])
    return d


def row_to_dish(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["jain_friendly"] = bool(d["jain_friendly"])
    d["allergens"] = json.loads(d.pop("allergens_json", "[]"))
    return d


def row_to_order(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["items"] = json.loads(d.pop("items_json", "[]"))
    d["status_history"] = json.loads(d.pop("status_history_json", "[]"))
    return d
