"""Broker interface. All adapters implement this; none log real keys."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


class OrderError(RuntimeError):
    pass


@dataclass
class Order:
    symbol: str
    side: Literal["BUY", "SELL"]
    qty: int
    product: str = "MIS"          # intraday
    order_type: str = "MARKET"
    price: float | None = None
    tag: str = "rl-options-bot"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Fill:
    order: Order
    fill_price: float
    charges: float
    ts: datetime
    id: str
    raw: dict[str, Any] = field(default_factory=dict)


class Broker(ABC):
    name: str = "broker"

    @abstractmethod
    def configured(self) -> bool:
        ...

    @abstractmethod
    def balance(self) -> float:
        ...

    @abstractmethod
    def positions(self) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def place_order(self, order: Order) -> Fill:
        ...

    @abstractmethod
    def blotter(self) -> list[dict[str, Any]]:
        ...

    def cancel_all(self) -> None:
        return None
