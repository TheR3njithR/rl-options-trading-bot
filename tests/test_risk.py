from __future__ import annotations

from rl_options_bot.risk.manager import RiskManager


def test_daily_loss_limit_blocks_entries(cfg):
    rm = RiskManager(cfg)
    eq0 = 500_000
    rm.reset_episode(eq0)
    # 3% down on the day, limit is 2%
    d = rm.decide(eq0 * 0.97, lots_open=0)
    assert d.allow_entry is False
    assert d.force_flatten is False
    assert "daily_loss" in d.reason
    d2 = rm.decide(eq0 * 0.97, lots_open=1)
    assert d2.force_flatten is True


def test_kill_switch_halts(cfg):
    rm = RiskManager(cfg)
    rm.reset_episode(500_000)
    rm.observe_equity(500_000)
    d = rm.decide(500_000 * 0.90, lots_open=1)  # 10% off peak, limit 8%
    assert d.halted is True
    assert d.force_flatten is True
    # stays halted even if equity recovers a bit
    d2 = rm.decide(480_000, lots_open=0)
    assert d2.halted is True
