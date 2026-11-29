"""Build the bar-level research tape: index + expiry + ATM IV + flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rl_options_bot.config import load_config, project_root, resolve_path
from rl_options_bot.data.bars import merge_real_and_synthetic
from rl_options_bot.data.calendar import IST, monthly_expiry_on_or_after, trading_days_from_index
from rl_options_bot.data.fetch_index import load_index
from rl_options_bot.options.pricing import atm_strike, years_to_expiry


def _annualised_realized_vol(close: pd.Series, window: int) -> pd.Series:
    rets = np.log(close / close.shift(1))
    # 20 trading-day close-to-close, annualised with 252.
    return rets.rolling(window, min_periods=max(5, window // 2)).std() * np.sqrt(252)


def build_dataset(
    cfg: dict | None = None,
    prefer: str = "fixture",
    max_days: int | None = None,
) -> pd.DataFrame:
    cfg = cfg or load_config()
    daily = load_index("daily", prefer=prefer, cfg=cfg)
    try:
        real_5m = load_index("5m", prefer=prefer, cfg=cfg)
    except FileNotFoundError:
        real_5m = None

    # Trim the daily index first so we do not synthesise years we will throw away.
    # Keep a 40-day warmup so realized vol has enough history.
    if max_days is not None and not daily.empty:
        last = pd.Timestamp(daily.index.max()).tz_localize(None)
        start_cut = last - pd.Timedelta(days=int(max_days) + 40)
        daily = daily[[pd.Timestamp(x).tz_localize(None) >= start_cut for x in daily.index]]
        if real_5m is not None and not real_5m.empty:
            def _naive(ts):
                ts = pd.Timestamp(ts)
                return ts.tz_localize(None) if ts.tzinfo is None else ts.tz_convert("Asia/Kolkata").tz_localize(None)
            real_5m = real_5m[[_naive(x) >= start_cut for x in real_5m.index]]

    bars = merge_real_and_synthetic(
        daily,
        real_5m,
        bar_minutes=int(cfg["market"]["bar_minutes"]),
        seed=int(cfg["train"]["seed"]),
    )
    if bars.empty:
        raise RuntimeError("No bars were produced")

    if max_days is not None:
        last = bars.index.max()
        start = last - pd.Timedelta(days=int(max_days))
        bars = bars[bars.index >= start]

    daily_close = daily.copy()
    daily_close.index = pd.DatetimeIndex(daily_close.index).tz_localize(None).normalize()
    rv = _annualised_realized_vol(daily_close["Close"], int(cfg["iv"]["realized_window_days"]))
    rv = rv.reindex(daily_close.index).ffill().bfill()
    trading_days = trading_days_from_index(daily_close.index)

    iv_cfg = cfg["iv"]
    market = cfg["market"]
    step = int(market["strike_step"])
    rates = cfg["rates"]

    records = []
    for ts, row in bars.iterrows():
        ts = pd.Timestamp(ts)
        if ts.tzinfo is None:
            ts = ts.tz_localize(IST)
        else:
            ts = ts.tz_convert(IST)
        session = ts.date()
        expiry = monthly_expiry_on_or_after(session, trading_days)
        expiry_ts = pd.Timestamp(expiry, tz=IST) + pd.Timedelta(hours=15, minutes=30)
        tte = years_to_expiry(ts, expiry_ts)
        spot = float(row["Close"])
        strike = atm_strike(spot, step)
        day_key = pd.Timestamp(session)
        rv_d = float(rv.loc[day_key]) if day_key in rv.index and pd.notna(rv.loc[day_key]) else float(iv_cfg["floor"])
        if not np.isfinite(rv_d) or rv_d <= 0:
            rv_d = float(iv_cfg["floor"])
        iv_atm = float(np.clip(rv_d * float(iv_cfg["atm_mult"]), iv_cfg["floor"], iv_cfg["cap"]))
        records.append(
            {
                "timestamp": ts,
                "session": session,
                "Open": float(row["Open"]),
                "High": float(row["High"]),
                "Low": float(row["Low"]),
                "Close": spot,
                "Volume": float(row["Volume"]),
                "bar_source": row["bar_source"],
                "expiry": expiry,
                "tte_years": tte,
                "atm_strike": strike,
                "realized_vol": rv_d,
                "iv_atm": iv_atm,
                "rate": float(rates["risk_free"]),
                "dividend_yield": float(rates["dividend_yield"]),
            }
        )
    out = pd.DataFrame.from_records(records).set_index("timestamp").sort_index()
    return out


def load_or_build_dataset(
    cfg: dict | None = None,
    cache_name: str = "research_tape.parquet",
    prefer: str = "fixture",
    max_days: int | None = None,
    force: bool = False,
) -> pd.DataFrame:
    cfg = cfg or load_config()
    cache_dir = resolve_path(cfg, "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path: Path = cache_dir / cache_name
    if path.exists() and not force:
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index)
        return df
    df = build_dataset(cfg, prefer=prefer, max_days=max_days)
    try:
        df.to_parquet(path)
    except Exception:
        df.to_csv(cache_dir / cache_name.replace(".parquet", ".csv"))
    return df


def default_fixture_tape(cfg: dict | None = None, max_days: int | None = 400) -> pd.DataFrame:
    """Build from shipped fixtures. max_days=None uses the full daily history."""
    return load_or_build_dataset(cfg, prefer="fixture", max_days=max_days, force=True)
