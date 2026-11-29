"""Assemble the observation vector used by the Gymnasium environment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rl_options_bot.features.indicators import log_return, rolling_vol, rsi

FEATURE_NAMES = [
    "ret_1",
    "ret_5",
    "ret_20",
    "rsi_14",
    "rv_short",
    "iv_atm",
    "iv_minus_rv",
    "tte_years",
    "minutes_into_session",
    "minutes_to_flatten",
    "pos_side",          # +1 CE, -1 PE, 0 flat
    "pos_delta",
    "pos_theta",
    "pos_vega",
    "unrealized_pnl_frac",
    "daily_pnl_frac",
    "kill_flag",
]

BARS_PER_DAY = 75
BARS_PER_YEAR = 75 * 252


def add_features(tape: pd.DataFrame) -> pd.DataFrame:
    out = tape.copy()
    close = out["Close"]
    out["ret_1"] = log_return(close, 1)
    out["ret_5"] = log_return(close, 5)
    out["ret_20"] = log_return(close, 20)
    out["rsi_14"] = rsi(close, 14) / 100.0
    out["rv_short"] = rolling_vol(close, 20, BARS_PER_YEAR)
    # minutes from 09:15 IST
    idx = out.index.tz_convert("Asia/Kolkata")
    minutes = pd.Series(idx.hour * 60 + idx.minute, index=out.index, dtype=float)
    start = 9 * 60 + 15
    flatten = 15 * 60 + 15
    out["minutes_into_session"] = ((minutes - start) / 375.0).clip(0, 1)
    out["minutes_to_flatten"] = ((flatten - minutes) / 375.0)
    out["iv_minus_rv"] = out["iv_atm"] - out["realized_vol"]
    return out


def observation_size() -> int:
    return len(FEATURE_NAMES)


def feature_vector(
    row: pd.Series,
    pos_side: float = 0.0,
    pos_delta: float = 0.0,
    pos_theta: float = 0.0,
    pos_vega: float = 0.0,
    unrealized_pnl_frac: float = 0.0,
    daily_pnl_frac: float = 0.0,
    kill_flag: float = 0.0,
) -> np.ndarray:
    vals = [
        float(row.get("ret_1", 0.0)),
        float(row.get("ret_5", 0.0)),
        float(row.get("ret_20", 0.0)),
        float(row.get("rsi_14", 0.5)),
        float(row.get("rv_short", 0.0)),
        float(row.get("iv_atm", 0.0)),
        float(row.get("iv_minus_rv", 0.0)),
        float(row.get("tte_years", 0.0)),
        float(row.get("minutes_into_session", 0.0)),
        float(row.get("minutes_to_flatten", 0.0)),
        float(pos_side),
        float(pos_delta),
        float(pos_theta),
        float(pos_vega) / 100.0,  # scale vega
        float(unrealized_pnl_frac),
        float(daily_pnl_frac),
        float(kill_flag),
    ]
    arr = np.asarray(vals, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr
