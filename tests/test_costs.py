from __future__ import annotations

from rl_options_bot.env.costs import apply_fill, transaction_charges


def test_sell_carries_stt_buy_carries_stamp(cfg):
    buy = transaction_charges(500, 30, 1, True, cfg)
    sell = transaction_charges(500, 30, 1, False, cfg)
    assert buy["stt"] == 0
    assert sell["stt"] > 0
    assert buy["stamp"] > 0
    assert sell["stamp"] == 0
    assert buy["total"] > 0 and sell["total"] > 0
    assert buy["gst"] > 0


def test_buy_fill_is_above_mid(cfg):
    px, ch = apply_fill(500, 30, 1, True, cfg)
    assert px > 500
    sx, _ = apply_fill(500, 30, 1, False, cfg)
    assert sx < 500
