"""Paper broker that fills against a provided mid and the project's cost model."""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import count
from typing import Any

from rl_options_bot.broker.base import Broker, Fill, Order, OrderError
from rl_options_bot.env.costs import apply_fill


class PaperBroker(Broker):
    name = "paper"

    def __init__(self, cfg: dict, starting_equity: float | None = None, lot_size: int | None = None):
        self.cfg = cfg
        self.cash = float(starting_equity or cfg["capital"]["starting_equity"])
        self.lot_size = int(lot_size or cfg["market"]["lot_size"])
        self._positions: dict[str, dict[str, Any]] = {}
        self._blotter: list[dict[str, Any]] = []
        self._ids = count(1)
        self._last_mids: dict[str, float] = {}

    def configured(self) -> bool:
        return True

    def set_mid(self, symbol: str, mid: float) -> None:
        self._last_mids[symbol] = float(mid)

    def balance(self) -> float:
        marked = 0.0
        for sym, pos in self._positions.items():
            mid = self._last_mids.get(sym, pos["avg_price"])
            marked += mid * pos["qty"]  # qty is in units (lots * lot_size)
        return self.cash + marked

    def positions(self) -> list[dict[str, Any]]:
        return list(self._positions.values())

    def place_order(self, order: Order) -> Fill:
        mid = order.price if order.price is not None else self._last_mids.get(order.symbol)
        if mid is None:
            raise OrderError(f"No mid for {order.symbol}")
        is_buy = order.side == "BUY"
        lots = max(int(order.qty) // self.lot_size, 1)
        px, charges = apply_fill(mid, self.lot_size, lots, is_buy, self.cfg)
        units = lots * self.lot_size
        notional = px * units
        fee = charges["total"]
        if is_buy:
            if notional + fee > self.cash:
                raise OrderError("Insufficient paper cash")
            self.cash -= notional + fee
            pos = self._positions.get(order.symbol, {"symbol": order.symbol, "qty": 0, "avg_price": 0.0})
            new_qty = pos["qty"] + units
            pos["avg_price"] = (pos["avg_price"] * pos["qty"] + notional) / new_qty if new_qty else 0.0
            pos["qty"] = new_qty
            self._positions[order.symbol] = pos
        else:
            pos = self._positions.get(order.symbol)
            if not pos or pos["qty"] < units:
                raise OrderError("No paper position to sell")
            self.cash += notional - fee
            pos["qty"] -= units
            if pos["qty"] == 0:
                self._positions.pop(order.symbol, None)
            else:
                self._positions[order.symbol] = pos
        fill = Fill(
            order=order,
            fill_price=px,
            charges=fee,
            ts=datetime.now(timezone.utc),
            id=f"PAPER-{next(self._ids)}",
            raw={"mid": mid, "charges": charges},
        )
        self._blotter.append(
            {
                "id": fill.id,
                "symbol": order.symbol,
                "side": order.side,
                "qty": units,
                "price": px,
                "charges": fee,
                "ts": fill.ts.isoformat(),
                "tag": order.tag,
            }
        )
        return fill

    def blotter(self) -> list[dict[str, Any]]:
        return list(self._blotter)
