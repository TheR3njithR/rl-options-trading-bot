"""Gymnasium environment for one-lot, long-only BANKNIFTY CE/PE day trading."""

from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from rl_options_bot.config import load_config
from rl_options_bot.data.calendar import is_at_or_after
from rl_options_bot.env.costs import apply_fill
from rl_options_bot.features.state import FEATURE_NAMES, add_features, feature_vector, observation_size
from rl_options_bot.options.pricing import black_scholes_price, greeks, implied_vol_smile
from rl_options_bot.risk.manager import RiskManager

ACTIONS = {0: "HOLD", 1: "BUY_CE", 2: "BUY_PE", 3: "EXIT"}
ACTION_HOLD, ACTION_BUY_CE, ACTION_BUY_PE, ACTION_EXIT = 0, 1, 2, 3


def _option_mid(row: pd.Series, strike: int, side: str, cfg: dict) -> float:
    iv = implied_vol_smile(
        float(row["iv_atm"]),
        float(row["Close"]),
        float(strike),
        put_skew=cfg["iv"]["put_skew"],
        call_wing=cfg["iv"]["call_wing"],
        floor=cfg["iv"]["floor"],
        cap=cfg["iv"]["cap"],
    )
    return black_scholes_price(
        float(row["Close"]),
        float(strike),
        float(row["tte_years"]),
        float(row["rate"]),
        iv,
        side,  # type: ignore[arg-type]
        dividend_yield=float(row["dividend_yield"]),
    )


def _option_greeks(row: pd.Series, strike: int, side: str, cfg: dict) -> dict[str, float]:
    iv = implied_vol_smile(
        float(row["iv_atm"]),
        float(row["Close"]),
        float(strike),
        put_skew=cfg["iv"]["put_skew"],
        call_wing=cfg["iv"]["call_wing"],
        floor=cfg["iv"]["floor"],
        cap=cfg["iv"]["cap"],
    )
    return greeks(
        float(row["Close"]),
        float(strike),
        float(row["tte_years"]),
        float(row["rate"]),
        iv,
        side,  # type: ignore[arg-type]
        dividend_yield=float(row["dividend_yield"]),
    )


class OptionTradingEnv(gym.Env):
    """Discrete-action, single-lot CE/PE environment.

    Reward is after-cost marked PnL scaled by config['reward']['pnl_scale'].
    Episodes walk a contiguous slice of the research tape and flatten each
    session at the configured flatten time (default 15:15 IST).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        tape: pd.DataFrame,
        cfg: dict | None = None,
        start: int = 0,
        end: int | None = None,
        apply_costs: bool = True,
        apply_risk: bool = True,
    ):
        super().__init__()
        self.cfg = cfg or load_config()
        if "ret_1" not in tape.columns:
            tape = add_features(tape)
        self.tape = tape.sort_index()
        self.start = int(start)
        self.end = int(end) if end is not None else len(self.tape)
        self.end = min(self.end, len(self.tape))
        if self.end - self.start < 10:
            raise ValueError("Tape slice is too short to trade")
        self.apply_costs = apply_costs
        self.apply_risk = apply_risk
        self.lot_size = int(self.cfg["market"]["lot_size"])
        self.max_lots = int(self.cfg["capital"]["max_lots"])
        self.flatten_time = self.cfg["market"]["flatten_time"]
        self.pnl_scale = float(self.cfg["reward"]["pnl_scale"])
        self.invalid_penalty = float(self.cfg["risk"]["invalid_action_penalty"])
        self.starting_equity = float(self.cfg["capital"]["starting_equity"])

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(observation_size(),), dtype=np.float32
        )
        self.risk = RiskManager(self.cfg)
        self._reset_state(self.start)

        self.trade_log: list[dict[str, Any]] = []
        self.equity_curve: list[tuple[pd.Timestamp, float]] = []

    # ------------------------------------------------------------------ state
    def _reset_state(self, idx: int) -> None:
        self.idx = idx
        self.equity = self.starting_equity
        self.peak_equity = self.equity
        self.cash = self.starting_equity
        self.side: Optional[str] = None  # 'CE' / 'PE'
        self.strike: Optional[int] = None
        self.lots = 0
        self.entry_price = 0.0
        self.entry_idx = -1
        self.risk.reset_episode(self.equity)
        self.session = None
        self.trade_log = []
        self.equity_curve = []
        self.terminated_flag = False
        self.truncated_flag = False

    def _row(self, idx: int | None = None) -> pd.Series:
        i = self.idx if idx is None else idx
        return self.tape.iloc[i]

    def _ts(self, idx: int | None = None) -> pd.Timestamp:
        i = self.idx if idx is None else idx
        return pd.Timestamp(self.tape.index[i])

    def _mark_value(self) -> float:
        if self.lots <= 0 or self.side is None:
            return 0.0
        mid = _option_mid(self._row(), int(self.strike), self.side, self.cfg)
        return mid * self.lot_size * self.lots

    def _position_greeks(self) -> dict[str, float]:
        if self.lots <= 0 or self.side is None:
            return {"delta": 0.0, "theta": 0.0, "vega": 0.0, "gamma": 0.0, "rho": 0.0, "price": 0.0}
        g = _option_greeks(self._row(), int(self.strike), self.side, self.cfg)
        scale = self.lot_size * self.lots
        return {k: (v * scale if k != "price" else v) for k, v in g.items()}

    def _sync_session(self) -> None:
        row = self._row()
        sess = row["session"]
        if self.session is None:
            self.session = sess
            self.risk.on_new_session(self.equity)
        elif sess != self.session:
            # New day — leftover positions should already have been flattened.
            if self.lots > 0:
                self._exit(reason="session_boundary")
            self.session = sess
            self.risk.on_new_session(self.equity)

    def _must_flatten(self) -> bool:
        ts = self._ts()
        if is_at_or_after(ts, self.flatten_time):
            return True
        # last bar of this session in the slice
        if self.idx + 1 >= self.end:
            return True
        nxt = self.tape.iloc[self.idx + 1]["session"]
        return nxt != self._row()["session"]

    def _equity(self) -> float:
        return self.cash + self._mark_value()

    # ------------------------------------------------------------------ orders
    def _buy(self, side: str, reason: str = "signal") -> dict | None:
        if self.lots > 0:
            return None
        row = self._row()
        strike = int(row["atm_strike"])
        mid = _option_mid(row, strike, side, self.cfg)
        if self.apply_costs:
            px, charges = apply_fill(mid, self.lot_size, self.max_lots, True, self.cfg)
        else:
            px, charges = mid, {"total": 0.0, "traded_price": mid}
        premium = px * self.lot_size * self.max_lots
        debit = premium + charges["total"]
        if debit > self.cash:
            return None
        self.cash -= debit
        self.side = side
        self.strike = strike
        self.lots = self.max_lots
        self.entry_price = px
        self.entry_idx = self.idx
        rec = {
            "time": self._ts(),
            "action": f"BUY_{side}",
            "reason": reason,
            "strike": strike,
            "price": px,
            "mid": mid,
            "premium": premium,
            "charges": charges["total"],
            "equity": self._equity(),
            "bar_source": row["bar_source"],
        }
        self.trade_log.append(rec)
        return rec

    def _exit(self, reason: str = "signal") -> dict | None:
        if self.lots <= 0 or self.side is None:
            return None
        row = self._row()
        mid = _option_mid(row, int(self.strike), self.side, self.cfg)
        if self.apply_costs:
            px, charges = apply_fill(mid, self.lot_size, self.lots, False, self.cfg)
        else:
            px, charges = mid, {"total": 0.0, "traded_price": mid}
        proceeds = px * self.lot_size * self.lots
        self.cash += proceeds - charges["total"]
        rec = {
            "time": self._ts(),
            "action": "EXIT",
            "reason": reason,
            "strike": int(self.strike),
            "side": self.side,
            "price": px,
            "mid": mid,
            "proceeds": proceeds,
            "charges": charges["total"],
            "entry_price": self.entry_price,
            "pnl": proceeds - charges["total"] - self.entry_price * self.lot_size * self.lots,
            "equity": self.cash,
            "bar_source": row["bar_source"],
            "bars_held": self.idx - self.entry_idx,
        }
        self.trade_log.append(rec)
        self.side = None
        self.strike = None
        self.lots = 0
        self.entry_price = 0.0
        self.entry_idx = -1
        return rec

    # ------------------------------------------------------------------ obs
    def _obs(self) -> np.ndarray:
        row = self._row()
        g = self._position_greeks()
        pos_side = 0.0 if self.lots <= 0 else (1.0 if self.side == "CE" else -1.0)
        day0 = self.risk.day_start_equity or self.starting_equity
        eq = self._equity()
        return feature_vector(
            row,
            pos_side=pos_side,
            pos_delta=g["delta"],
            pos_theta=g["theta"],
            pos_vega=g["vega"],
            unrealized_pnl_frac=(
                (self._mark_value() - self.entry_price * self.lot_size * self.lots) / max(self.starting_equity, 1.0)
                if self.lots
                else 0.0
            ),
            daily_pnl_frac=(eq - day0) / max(day0, 1.0),
            kill_flag=1.0 if self.risk.halted else 0.0,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        start = self.start
        if options and "start" in options:
            start = int(options["start"])
        self._reset_state(start)
        self._sync_session()
        eq = self._equity()
        self.equity_curve.append((self._ts(), eq))
        return self._obs(), {"equity": eq}

    def step(self, action: int):
        action = int(action)
        if action not in ACTIONS:
            raise ValueError(action)

        self._sync_session()
        eq_before = self._equity()
        penalty = 0.0
        info: dict[str, Any] = {}

        decision = self.risk.decide(eq_before, self.lots) if self.apply_risk else None
        halt = bool(decision and decision.halted)
        force = bool(decision and decision.force_flatten)
        allow_entry = True if decision is None else decision.allow_entry

        # Forced flatten (risk, clock, or end of session)
        must = force or self._must_flatten() or halt
        if must and self.lots > 0:
            reason = "flatten_clock" if self._must_flatten() else (decision.reason if decision else "force")
            self._exit(reason=reason)
            info["forced_exit"] = reason

        if not must:
            name = ACTIONS[action]
            if name == "HOLD":
                pass
            elif name == "EXIT":
                if self.lots > 0:
                    self._exit(reason="signal")
                else:
                    penalty += self.invalid_penalty
            elif name in ("BUY_CE", "BUY_PE"):
                want = "CE" if name == "BUY_CE" else "PE"
                if self.lots > 0:
                    if self.side == want:
                        penalty += self.invalid_penalty
                    else:
                        # flip: exit then enter if allowed
                        self._exit(reason="flip")
                        if allow_entry and not halt:
                            rec = self._buy(want, reason="flip")
                            if rec is None:
                                penalty += self.invalid_penalty
                        else:
                            penalty += self.invalid_penalty
                else:
                    if allow_entry and not halt:
                        rec = self._buy(want, reason="signal")
                        if rec is None:
                            penalty += self.invalid_penalty
                    else:
                        penalty += self.invalid_penalty

        # Advance one bar (unless this was the last index)
        last = self.idx >= self.end - 1
        if not last:
            self.idx += 1
            self._sync_session()

        eq_after = self._equity()
        self.equity = eq_after
        self.equity_curve.append((self._ts(), eq_after))
        pnl = eq_after - eq_before
        reward = pnl / self.pnl_scale - penalty

        terminated = last
        truncated = False
        info.update(
            {
                "equity": eq_after,
                "pnl": pnl,
                "action": ACTIONS[action],
                "halted": halt,
                "lots": self.lots,
                "bar_source": self._row()["bar_source"],
            }
        )
        return self._obs(), float(reward), terminated, truncated, info
