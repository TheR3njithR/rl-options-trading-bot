"""Zerodha Kite Connect adapter.

Reads credentials only from environment variables. Default mode is dry-run:
we build a Kite-shaped payload and refuse to send it unless BROKER_DRY_RUN
is explicitly set to 'false' *and* all keys are present. This course never
places a live order from the demo scripts.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from itertools import count
from typing import Any

from rl_options_bot.broker.base import Broker, Fill, Order, OrderError


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


class KiteBroker(Broker):
    name = "kite"

    def __init__(self, dry_run: bool | None = None):
        self.api_key = _env("KITE_API_KEY")
        self.api_secret = _env("KITE_API_SECRET")
        self.access_token = _env("KITE_ACCESS_TOKEN")
        if dry_run is None:
            dry_run = _env("BROKER_DRY_RUN").lower() != "false"
        self.dry_run = dry_run
        self._blotter: list[dict[str, Any]] = []
        self._ids = count(1)

    def configured(self) -> bool:
        return bool(self.api_key and self.access_token)

    def _payload(self, order: Order) -> dict[str, Any]:
        # Field names follow Kite Connect's place_order kwargs (variety/tradingsymbol/...).
        return {
            "variety": "regular",
            "exchange": "NFO",
            "tradingsymbol": order.symbol,
            "transaction_type": order.side,
            "quantity": int(order.qty),
            "product": order.product,          # MIS = intraday
            "order_type": order.order_type,    # MARKET / LIMIT
            "price": order.price or 0,
            "tag": order.tag[:20] if order.tag else None,
        }

    def balance(self) -> float:
        if not self.configured():
            raise OrderError("Kite is not configured. Set KITE_API_KEY and KITE_ACCESS_TOKEN in the environment.")
        if self.dry_run:
            return 0.0
        raise OrderError("Live Kite balance calls are disabled in this educational project.")

    def positions(self) -> list[dict[str, Any]]:
        if not self.configured():
            raise OrderError("Kite is not configured.")
        if self.dry_run:
            return []
        raise OrderError("Live Kite position calls are disabled in this educational project.")

    def place_order(self, order: Order) -> Fill:
        payload = self._payload(order)
        if not self.configured():
            raise OrderError(
                "Kite is not configured. Copy .env.example to .env, add KITE_API_KEY / "
                "KITE_ACCESS_TOKEN, and keep BROKER_DRY_RUN=true until you know what you are doing."
            )
        if self.dry_run:
            oid = f"KITE-DRY-{next(self._ids)}"
            rec = {
                "id": oid,
                "status": "dry_run",
                "payload": payload,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            self._blotter.append(rec)
            return Fill(
                order=order,
                fill_price=float(order.price or 0.0),
                charges=0.0,
                ts=datetime.now(timezone.utc),
                id=oid,
                raw=rec,
            )
        raise OrderError(
            "Refusing to send a live Kite order from this educational codebase. "
            "Use the paper broker, or write your own live client after you have reviewed the risk controls."
        )

    def blotter(self) -> list[dict[str, Any]]:
        return list(self._blotter)

    def login_hint(self) -> str:
        return (
            "Open https://kite.trade/, create a Kite Connect app, then complete the "
            "request-token flow to obtain KITE_ACCESS_TOKEN. Never paste keys into source files."
        )
