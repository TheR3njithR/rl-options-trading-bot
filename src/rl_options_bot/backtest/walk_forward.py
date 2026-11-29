"""Walk-forward evaluation and a simple non-RL baseline."""

from __future__ import annotations

from typing import Callable

import pandas as pd

from rl_options_bot.backtest.metrics import compute_metrics
from rl_options_bot.env.trading_env import ACTION_BUY_CE, ACTION_BUY_PE, ACTION_EXIT, ACTION_HOLD, OptionTradingEnv


Policy = Callable[[object, object], int]


def rsi_momentum_policy(env: OptionTradingEnv, obs) -> int:
    """Tiny non-RL baseline: buy CE when RSI is high, PE when low, else hold/exit.

    This is a comparison tool, not a recommended strategy.
    """
    row = env._row()
    rsi = float(row.get("rsi_14", 0.5))
    if env.lots > 0:
        # exit if RSI comes back toward 0.5 or flatten clock is near
        if env.side == "CE" and rsi < 0.55:
            return ACTION_EXIT
        if env.side == "PE" and rsi > 0.45:
            return ACTION_EXIT
        return ACTION_HOLD
    if rsi >= 0.60:
        return ACTION_BUY_CE
    if rsi <= 0.40:
        return ACTION_BUY_PE
    return ACTION_HOLD


def run_policy(env: OptionTradingEnv, policy: Policy, model=None) -> tuple[pd.Series, pd.DataFrame]:
    obs, _ = env.reset()
    done = False
    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
            if hasattr(action, "reshape"):
                action = int(action.reshape(-1)[0])
            else:
                action = int(action)
        else:
            action = int(policy(env, obs))
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    eq = pd.Series({ts: v for ts, v in env.equity_curve}, name="equity")
    trades = pd.DataFrame(env.trade_log)
    return eq, trades


def _folds(n: int, train_bars: int, test_bars: int, min_folds: int) -> list[tuple[int, int, int, int]]:
    folds = []
    start = 0
    while start + train_bars + test_bars <= n:
        tr0, tr1 = start, start + train_bars
        te0, te1 = tr1, tr1 + test_bars
        folds.append((tr0, tr1, te0, te1))
        start += test_bars
    if not folds and n > train_bars // 2:
        # shorten so tests still get at least one fold
        tb = max(80, n // 3)
        te = max(40, n // 6)
        if tb + te <= n:
            folds.append((0, tb, tb, tb + te))
    return folds[: max(min_folds * 3, 8)]  # cap so a demo cannot explode


def walk_forward(
    tape: pd.DataFrame,
    cfg: dict,
    model=None,
    policy: Policy | None = None,
    algo_name: str = "policy",
) -> dict:
    """Evaluate a frozen policy/model on rolling test windows.

    Training of RL agents is done *outside* this function on each train
    window when callers want a true walk-forward fit. For a frozen model
    we only score the test windows (honest for a model trained on earlier
    data; overstated if the model saw the whole tape).
    """
    n = len(tape)
    bt = cfg["backtest"]
    folds = _folds(n, int(bt["train_bars"]), int(bt["test_bars"]), int(bt["min_folds"]))
    fold_rows = []
    eq_parts = []
    trade_parts = []
    for i, (tr0, tr1, te0, te1) in enumerate(folds, 1):
        env = OptionTradingEnv(tape, cfg, start=te0, end=te1)
        if model is None and policy is None:
            policy = rsi_momentum_policy
        eq, trades = run_policy(env, policy or rsi_momentum_policy, model=model)
        m = compute_metrics(eq, trades if not trades.empty else None, starting_equity=cfg["capital"]["starting_equity"])
        m["fold"] = i
        m["test_start"] = str(tape.index[te0])
        m["test_end"] = str(tape.index[te1 - 1])
        m["train_start"] = str(tape.index[tr0])
        m["train_end"] = str(tape.index[tr1 - 1])
        m["algo"] = algo_name
        fold_rows.append(m)
        if not eq.empty:
            eq_parts.append(eq)
        if trades is not None and not trades.empty:
            trades = trades.copy()
            trades["fold"] = i
            trade_parts.append(trades)
    folds_df = pd.DataFrame(fold_rows)
    equity = pd.concat(eq_parts) if eq_parts else pd.Series(dtype=float)
    trades = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
    summary = compute_metrics(equity, trades if not trades.empty else None, starting_equity=cfg["capital"]["starting_equity"])
    summary["algo"] = algo_name
    summary["n_folds"] = len(fold_rows)
    # Mean fold return — each fold starts from the same configured capital,
    # so we must not chain fold equities as if they were one compounded path.
    if not folds_df.empty:
        summary["mean_fold_return"] = float(folds_df["total_return"].mean())
        summary["median_fold_return"] = float(folds_df["total_return"].median())
        summary["mean_fold_max_drawdown"] = float(folds_df["max_drawdown"].mean())
    return {"summary": summary, "folds": folds_df, "equity": equity, "trades": trades}
