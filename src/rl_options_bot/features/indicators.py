"""Small, dependency-light indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def log_return(close: pd.Series, lag: int) -> pd.Series:
    return np.log(close / close.shift(lag)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def rolling_vol(close: pd.Series, window: int, bars_per_year: float) -> pd.Series:
    r = np.log(close / close.shift(1))
    return r.rolling(window, min_periods=max(5, window // 3)).std().fillna(0.0) * np.sqrt(bars_per_year)
