"""Load BANKNIFTY / Nifty Bank index history.

Primary source: Yahoo Finance symbol ^NSEBANK.
Fixtures under data/fixtures/ ship with the repo so the project runs offline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rl_options_bot.config import load_config, resolve_path

YAHOO_TICKERS = ("^NSEBANK",)


def _flatten_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]).title() if isinstance(c, tuple) else str(c).title() for c in out.columns]
    else:
        out.columns = [str(c).title() for c in out.columns]
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    out = out[keep].dropna(how="all")
    out.index = pd.to_datetime(out.index)
    out.index.name = "Date"
    return out


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    return _flatten_ohlc(df)


def load_fixture(kind: str = "daily", cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    fixtures = resolve_path(cfg, "fixtures")
    names = {
        "daily": "banknifty_daily.csv",
        "5m": "banknifty_5m.csv",
        "15m": "banknifty_15m.csv",
    }
    path = fixtures / names[kind]
    if not path.exists():
        raise FileNotFoundError(f"Missing fixture {path}")
    return _read_csv(path)


def fetch_yahoo(interval: str = "1d", period: str = "5y", symbol: str = "^NSEBANK") -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    return _flatten_ohlc(raw)


def load_index(
    kind: str = "daily",
    prefer: str = "fixture",
    cfg: dict | None = None,
) -> pd.DataFrame:
    """Load index bars.

    prefer='fixture' uses the shipped CSV (offline, reproducible).
    prefer='yahoo' tries the network and falls back to the fixture.
    """
    if prefer == "fixture":
        return load_fixture(kind, cfg)
    interval = {"daily": "1d", "5m": "5m", "15m": "15m"}[kind]
    period = "5y" if kind == "daily" else "60d"
    try:
        df = fetch_yahoo(interval=interval, period=period)
        if df is not None and len(df) > 10:
            return df
    except Exception:
        pass
    return load_fixture(kind, cfg)
