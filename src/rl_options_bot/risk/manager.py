"""Hard risk constraints: position cap, daily loss limit, kill switch."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskDecision:
    allow_entry: bool
    force_flatten: bool
    halted: bool
    reason: str


class RiskManager:
    def __init__(self, cfg: dict):
        r = cfg["risk"]
        self.daily_loss_limit_frac = float(r["daily_loss_limit_frac"])
        self.kill_drawdown_frac = float(r["kill_drawdown_frac"])
        self.max_lots = int(cfg["capital"]["max_lots"])
        self.halted = False
        self.peak_equity: float | None = None
        self.day_start_equity: float | None = None
        self.daily_blocked = False

    def reset_episode(self, equity: float) -> None:
        self.halted = False
        self.peak_equity = equity
        self.day_start_equity = equity
        self.daily_blocked = False

    def on_new_session(self, equity: float) -> None:
        self.day_start_equity = equity
        self.daily_blocked = False
        # kill switch is per-run, not cleared at the session boundary

    def observe_equity(self, equity: float) -> None:
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        if self.day_start_equity is None:
            self.day_start_equity = equity

    def decide(self, equity: float, lots_open: int) -> RiskDecision:
        self.observe_equity(equity)
        peak = self.peak_equity or equity
        day0 = self.day_start_equity or equity
        if peak > 0 and (peak - equity) / peak >= self.kill_drawdown_frac:
            self.halted = True
            return RiskDecision(False, True, True, "kill_switch_drawdown")
        if self.halted:
            return RiskDecision(False, True, True, "kill_switch_active")
        daily_pnl = equity - day0
        if day0 > 0 and daily_pnl <= -self.daily_loss_limit_frac * day0:
            self.daily_blocked = True
            return RiskDecision(False, lots_open > 0, False, "daily_loss_limit")
        if self.daily_blocked:
            return RiskDecision(False, False, False, "daily_loss_limit")
        if lots_open >= self.max_lots:
            return RiskDecision(False, False, False, "max_lots")
        return RiskDecision(True, False, False, "ok")
