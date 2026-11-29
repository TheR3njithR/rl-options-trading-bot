"""After-cost metrics. Computed from the env equity curve and trade blotter."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
    starting_equity: float | None = None,
    bars_per_year: float = 75 * 252,
) -> dict:
    eq = equity.astype(float).dropna()
    if eq.empty:
        return {"n_bars": 0, "total_return": 0.0}
    start = float(starting_equity if starting_equity is not None else eq.iloc[0])
    end = float(eq.iloc[-1])
    total_return = (end / start) - 1.0 if start else 0.0
    rets = eq.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vol = float(rets.std())
    mean = float(rets.mean())
    sharpe = float(mean / vol * np.sqrt(bars_per_year)) if vol > 1e-12 else 0.0
    roll_max = eq.cummax()
    dd = eq / roll_max - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0

    out = {
        "n_bars": int(len(eq)),
        "start_equity": start,
        "end_equity": end,
        "total_return": total_return,
        "max_drawdown": max_dd,
        "sharpe_bar_ann": sharpe,
        "n_trades": 0,
        "win_rate": float("nan"),
        "avg_trade_pnl": float("nan"),
        "turnover_premium": 0.0,
        "total_charges": 0.0,
        "profit_factor": float("nan"),
    }
    if trades is None or trades.empty:
        return out
    exits = trades[trades["action"] == "EXIT"].copy() if "action" in trades.columns else trades
    if "pnl" in exits.columns and len(exits):
        pnls = exits["pnl"].astype(float)
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        out["n_trades"] = int(len(exits))
        out["win_rate"] = float((pnls > 0).mean())
        out["avg_trade_pnl"] = float(pnls.mean())
        out["profit_factor"] = float(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else float("inf")
    if "charges" in trades.columns:
        out["total_charges"] = float(trades["charges"].fillna(0).sum())
    if "premium" in trades.columns:
        out["turnover_premium"] = float(trades["premium"].fillna(0).sum())
    return out
