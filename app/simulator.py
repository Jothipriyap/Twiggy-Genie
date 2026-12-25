"""Background order lifecycle simulator + in-memory SSE fan-out hub.

Advances active orders through:
PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from app.config import ORDER_STAGE_SECONDS
from app.db import Database, utcnow_iso

LIFECYCLE = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]
STAGE_NOTES = {
    "PLACED": "Order received by Twiggy",
    "ACCEPTED": "Restaurant accepted your order",
    "PREPARING": "Kitchen is freshly preparing your dishes",
    "OUT_FOR_DELIVERY": "Delivery partner is on the way",
    "DELIVERED": "Delivered! Enjoy your meal.",
}


class OrderSimulator:
    def __init__(self, db: Database, stage_seconds: float = ORDER_STAGE_SECONDS):
        self.db = db
        self.stage_seconds = max(0.5, float(stage_seconds))
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._task: asyncio.Task[None] | None = None
        self._stopped = False

    def subscribe(self, order_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        self._subscribers.setdefault(order_id, set()).add(q)
        return q

    def unsubscribe(self, order_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(order_id)
        if not subs:
            return
        subs.discard(q)
        if not subs:
            self._subscribers.pop(order_id, None)

    def publish(self, order: dict[str, Any]) -> None:
        order_id = order["id"]
        subs = list(self._subscribers.get(order_id, set()))
        for q in subs:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(order)
            except Exception:
                pass

    def advance_order_once(self, order_id: str) -> dict[str, Any] | None:
        """Advance a single order one step forward (also callable directly by tests)."""
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
            if not row:
                return None
            current = row["status"]
            if current in ("DELIVERED", "CANCELLED"):
                return None
            try:
                idx = LIFECYCLE.index(current)
            except ValueError:
                return None
            if idx >= len(LIFECYCLE) - 1:
                return None
            nxt = LIFECYCLE[idx + 1]
            now = utcnow_iso()
            history = json.loads(row["status_history_json"] or "[]")
            history.append({"status": nxt, "at": now, "note": STAGE_NOTES[nxt]})
            conn.execute(
                """
                UPDATE orders
                SET status = ?, status_history_json = ?, updated_at = ?
                WHERE id = ? AND status = ?
                """,
                (nxt, json.dumps(history), now, order_id, current),
            )
            updated = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
            if not updated:
                return None
            out = dict(updated)
            out["items"] = json.loads(out.pop("items_json", "[]"))
            out["status_history"] = json.loads(out.pop("status_history_json", "[]"))
        self.publish(out)
        return out

    def tick(self) -> list[dict[str, Any]]:
        """Check all active orders and advance any whose last update is >= stage_seconds old."""
        from datetime import datetime, timezone

        now_dt = datetime.now(timezone.utc)
        due_ids: list[str] = []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, updated_at FROM orders
                WHERE status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'OUT_FOR_DELIVERY')
                """
            ).fetchall()
            for r in rows:
                try:
                    updated_dt = datetime.fromisoformat(r["updated_at"])
                    if updated_dt.tzinfo is None:
                        updated_dt = updated_dt.replace(tzinfo=timezone.utc)
                    elapsed = (now_dt - updated_dt).total_seconds()
                    if elapsed >= self.stage_seconds:
                        due_ids.append(r["id"])
                except Exception:
                    continue

        advanced: list[dict[str, Any]] = []
        for oid in due_ids:
            updated = self.advance_order_once(oid)
            if updated:
                advanced.append(updated)
        return advanced

    async def _loop(self) -> None:
        while not self._stopped:
            try:
                self.tick()
            except Exception:
                pass
            await asyncio.sleep(min(2.0, self.stage_seconds / 2.0))

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stopped = False
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
