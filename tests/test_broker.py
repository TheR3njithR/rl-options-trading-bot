from __future__ import annotations

import pytest

from rl_options_bot.broker.base import Order, OrderError
from rl_options_bot.broker.fyers import FyersBroker
from rl_options_bot.broker.kite import KiteBroker
from rl_options_bot.broker.paper import PaperBroker


def test_paper_buy_sell(cfg):
    b = PaperBroker(cfg)
    start = b.balance()
    b.set_mid("BANKNIFTYTESTCE", 400)
    fill = b.place_order(Order(symbol="BANKNIFTYTESTCE", side="BUY", qty=30, price=400))
    assert fill.id.startswith("PAPER-")
    assert b.balance() < start
    assert b.positions()
    b.set_mid("BANKNIFTYTESTCE", 420)
    b.place_order(Order(symbol="BANKNIFTYTESTCE", side="SELL", qty=30, price=420))
    assert b.positions() == []
    assert len(b.blotter()) == 2


def test_kite_unconfigured_raises():
    k = KiteBroker(dry_run=True)
    with pytest.raises(OrderError, match="not configured"):
        k.place_order(Order(symbol="BANKNIFTY25NOV63000CE", side="BUY", qty=30, price=100))


def test_kite_dry_run_with_env(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "demo")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "demo")
    k = KiteBroker(dry_run=True)
    assert k.configured()
    fill = k.place_order(Order(symbol="BANKNIFTY25NOV63000CE", side="BUY", qty=30, price=100))
    assert fill.id.startswith("KITE-DRY-")
    assert fill.raw["payload"]["exchange"] == "NFO"
    assert fill.raw["payload"]["tradingsymbol"].endswith("CE")


def test_fyers_dry_run_with_env(monkeypatch):
    monkeypatch.setenv("FYERS_APP_ID", "demo")
    monkeypatch.setenv("FYERS_ACCESS_TOKEN", "demo")
    f = FyersBroker(dry_run=True)
    fill = f.place_order(Order(symbol="BANKNIFTY25NOV63000CE", side="BUY", qty=30, price=100))
    assert fill.id.startswith("FYERS-DRY-")
    assert fill.raw["payload"]["side"] == 1
    assert fill.raw["payload"]["productType"] == "INTRADAY"


def test_adapters_refuse_live(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "demo")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "demo")
    k = KiteBroker(dry_run=False)
    with pytest.raises(OrderError, match="Refusing"):
        k.place_order(Order(symbol="X", side="BUY", qty=30, price=1))
