"""Bar-by-bar live loop.

The default feed is a simulated clock over the research tape (or a recent
slice of it). A Yahoo poll hook is provided for a later VM but is not
required for the course demo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from rl_options_bot.broker.base import Broker, Order
from rl_options_bot.broker.paper import PaperBroker
from rl_options_bot.config import load_config
from rl_options_bot.env.trading_env import ACTIONS, OptionTradingEnv
from rl_options_bot.monitoring.alerts import AlertSink
from rl_options_bot.monitoring.logging_setup import get_logger
from rl_options_bot.options.pricing import black_scholes_price, implied_vol_smile
from rl_options_bot.risk.manager import RiskManager

log = get_logger("live")


@dataclass
class LoopResult:
    steps: int
    blotter: list
    alerts: list
    equity: float
    halted: bool


def _symbol(side: str, strike: int, expiry) -> str:
    # Educational tradingsymbol stand-in, e.g. BANKNIFTY26NOV63000CE
    exp = pd.Timestamp(expiry).strftime("%d%b%Y").upper()
    return f"BANKNIFTY{exp}{int(strike)}{side}"


def _mid(row, strike, side, cfg) -> float:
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
        side,
        dividend_yield=float(row["dividend_yield"]),
    )


def run_live_loop(
    tape: pd.DataFrame,
    cfg: dict | None = None,
    model=None,
    policy: Callable | None = None,
    broker: Broker | None = None,
    start: int = 0,
    end: int | None = None,
    alerts: AlertSink | None = None,
) -> LoopResult:
    cfg = cfg or load_config()
    alerts = alerts or AlertSink()
    env = OptionTradingEnv(tape, cfg, start=start, end=end)
    broker = broker or PaperBroker(cfg)
    risk = env.risk
    obs, info = env.reset()
    steps = 0
    lot = int(cfg["market"]["lot_size"]) * int(cfg["capital"]["max_lots"])

    while True:
        row = env._row()
        # Keep the paper book in sync with the tape, even before we act.
        if isinstance(broker, PaperBroker) and env.lots > 0 and env.side and env.strike:
            sym = _symbol(env.side, int(env.strike), row["expiry"])
            broker.set_mid(sym, _mid(row, int(env.strike), env.side, cfg))

        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action.reshape(-1)[0]) if hasattr(action, "reshape") else int(action)
        elif policy is not None:
            action = int(policy(env, obs))
        else:
            from rl_options_bot.backtest.walk_forward import rsi_momentum_policy

            action = int(rsi_momentum_policy(env, obs))

        lots_before = env.lots
        side_before = env.side
        strike_before = env.strike
        obs, reward, terminated, truncated, step_info = env.step(action)
        steps += 1

        # Mirror fills onto the broker (paper) so the blotter is visible
        # outside the env. The env remains the source of truth for PnL.
        if isinstance(broker, PaperBroker):
            _mirror_broker(broker, env, lots_before, side_before, strike_before, row, cfg, lot)

        if step_info.get("halted"):
            alerts.kill_switch(step_info.get("equity"), "live_loop")
        if risk.daily_blocked and lots_before > 0 and env.lots == 0:
            alerts.daily_limit(step_info.get("equity"), "live_loop")

        log.info(
            "step=%s action=%s equity=%.2f lots=%s halted=%s",
            steps,
            ACTIONS[action],
            step_info.get("equity"),
            step_info.get("lots"),
            step_info.get("halted"),
        )
        if terminated or truncated:
            break

    return LoopResult(
        steps=steps,
        blotter=broker.blotter(),
        alerts=alerts.history(),
        equity=float(env.equity),
        halted=bool(env.risk.halted),
    )


def _mirror_broker(broker: PaperBroker, env, lots_before, side_before, strike_before, row, cfg, lot) -> None:
    # Detect a new entry
    if lots_before == 0 and env.lots > 0 and env.trade_log:
        last = env.trade_log[-1]
        if str(last.get("action", "")).startswith("BUY_"):
            side = last["action"].split("_")[1]
            sym = _symbol(side, int(last["strike"]), row["expiry"])
            broker.set_mid(sym, float(last.get("mid", last["price"])))
            try:
                broker.place_order(Order(symbol=sym, side="BUY", qty=lot, price=float(last["mid"])))
            except Exception as exc:  # noqa: BLE001
                log.warning("paper buy skipped: %s", exc)
    # Detect an exit
    if lots_before > 0 and env.lots == 0 and env.trade_log:
        last = env.trade_log[-1]
        if last.get("action") == "EXIT" and side_before and strike_before:
            sym = _symbol(side_before, int(strike_before), row["expiry"])
            broker.set_mid(sym, float(last.get("mid", last["price"])))
            try:
                broker.place_order(Order(symbol=sym, side="SELL", qty=lot, price=float(last["mid"])))
            except Exception as exc:  # noqa: BLE001
                log.warning("paper sell skipped: %s", exc)
