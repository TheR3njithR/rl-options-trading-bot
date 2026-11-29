"""Fyers API v3 adapter. Same safety rules as the Kite adapter."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from itertools import count
from typing import Any

from rl_options_bot.broker.base import Broker, Fill, Order, OrderError


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


class FyersBroker(Broker):
    name = "fyers"

    def __init__(self, dry_run: bool | None = None):
        self.app_id = _env("FYERS_APP_ID")
        self.secret = _env("FYERS_SECRET_KEY")
        self.access_token = _env("FYERS_ACCESS_TOKEN")
        if dry_run is None:
            dry_run = _env("BROKER_DRY_RUN").lower() != "false"
        self.dry_run = dry_run
        self._blotter: list[dict[str, Any]] = []
        self._ids = count(1)

    def configured(self) -> bool:
        return bool(self.app_id and self.access_token)

    def _payload(self, order: Order) -> dict[str, Any]:
        # Field names follow Fyers v3 /orders/sync.
        return {
            "symbol": f"NSE:{order.symbol}" if ":" not in order.symbol else order.symbol,
            "qty": int(order.qty),
            "type": 2 if order.order_type == "MARKET" else 1,
            "side": 1 if order.side == "BUY" else -1,
            "productType": "INTRADAY",
            "limitPrice": order.price or 0,
            "stopPrice": 0,
            "validity": "DAY",
            "disclosedQty": 0,
            "offlineOrder": False,
            "orderTag": order.tag,
        }

    def balance(self) -> float:
        if not self.configured():
            raise OrderError("Fyers is not configured. Set FYERS_APP_ID and FYERS_ACCESS_TOKEN.")
        if self.dry_run:
            return 0.0
        raise OrderError("Live Fyers balance calls are disabled in this educational project.")

    def positions(self) -> list[dict[str, Any]]:
        if not self.configured():
            raise OrderError("Fyers is not configured.")
        if self.dry_run:
            return []
        raise OrderError("Live Fyers position calls are disabled in this educational project.")

    def place_order(self, order: Order) -> Fill:
        payload = self._payload(order)
        if not self.configured():
            raise OrderError(
                "Fyers is not configured. Copy .env.example to .env, add FYERS_APP_ID / "
                "FYERS_ACCESS_TOKEN, and keep BROKER_DRY_RUN=true."
            )
        if self.dry_run:
            oid = f"FYERS-DRY-{next(self._ids)}"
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
            "Refusing to send a live Fyers order from this educational codebase. Use the paper broker."
        )

    def blotter(self) -> list[dict[str, Any]]:
        return list(self._blotter)

    def login_hint(self) -> str:
        return "Create an app at https://myapi.fyers.in/ and generate FYERS_ACCESS_TOKEN. Never commit it."
