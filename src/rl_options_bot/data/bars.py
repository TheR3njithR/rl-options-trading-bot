"""Session-aware 5-minute bars: real Yahoo bars plus synthetic history.

When Yahoo 5-minute history is missing (it only covers a short window),
we synthesise a 5-minute path from that day's official OHLC. The
`bar_source` column is `yahoo_5m` or `synthetic_5m` so a backtest can
never pretend synthetic bars were exchange ticks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rl_options_bot.data.calendar import IST, combine_session

BARS_PER_DAY = 75  # 09:15 inclusive through 15:25 (the 15:25–15:30 bar)


def to_ist(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        # Daily fixtures are date-only (midnight). Intraday Yahoo bars are IST.
        # For naive timestamps with a time component, assume IST; for midnight dates, localize as IST dates.
        return idx.tz_localize(IST)
    return idx.tz_convert(IST)


def session_index(d, bar_minutes: int = 5) -> pd.DatetimeIndex:
    start = combine_session(d, "09:15")
    # last bar starts at 15:25
    end = combine_session(d, "15:25")
    return pd.date_range(start, end, freq=f"{bar_minutes}min")


def _path_from_ohlc(o: float, h: float, l: float, c: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """A path that starts at O, ends at C, and touches H and L."""
    if n < 4:
        n = 4
    # Two interior times for the high and the low.
    i_h, i_l = np.sort(rng.choice(np.arange(1, n - 1), size=2, replace=False))
    # If the close is nearer the high, put the high later, and vice versa.
    if abs(c - h) < abs(c - l):
        # high closer to close — make i_h the later of the two
        i_h, i_l = max(i_h, i_l), min(i_h, i_l)
    else:
        i_h, i_l = min(i_h, i_l), max(i_h, i_l)

    anchors_t = np.array([0, i_h, i_l, n - 1], dtype=float)
    anchors_p = np.array([o, h, l, c], dtype=float)
    order = np.argsort(anchors_t)
    anchors_t, anchors_p = anchors_t[order], anchors_p[order]
    t = np.arange(n)
    path = np.interp(t, anchors_t, anchors_p)
    # Mild noise, then re-clamp into [L, H] and restore anchors.
    span = max(h - l, 1.0)
    noise = rng.normal(0.0, 0.04 * span, size=n)
    path = path + noise
    path[0], path[n - 1] = o, c
    path[int(i_h)] = h
    path[int(i_l)] = l
    path = np.clip(path, l, h)
    path[0], path[n - 1] = o, c
    path[int(i_h)] = h
    path[int(i_l)] = l
    return path


def synthesise_day(o: float, h: float, l: float, c: float, volume: float, d, bar_minutes: int, rng) -> pd.DataFrame:
    idx = session_index(d, bar_minutes)
    n = len(idx)
    close = _path_from_ohlc(o, h, l, c, n, rng)
    # Bar OHLC from a close path: open is previous close (or day open).
    opens = np.empty(n)
    opens[0] = o
    opens[1:] = close[:-1]
    highs = np.maximum(opens, close)
    lows = np.minimum(opens, close)
    # Allocate a little intra-bar range, still inside the day range.
    wiggle = 0.15 * max(h - l, 1.0)
    highs = np.minimum(h, highs + wiggle * 0.15)
    lows = np.maximum(l, lows - wiggle * 0.15)
    highs = np.maximum(highs, np.maximum(opens, close))
    lows = np.minimum(lows, np.minimum(opens, close))
    vol = np.full(n, max(float(volume), 0.0) / n)
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": close, "Volume": vol, "bar_source": "synthetic_5m"},
        index=idx,
    )


def synthesise_from_daily(daily: pd.DataFrame, bar_minutes: int = 5, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    daily = daily.copy()
    daily.index = to_ist(daily.index).normalize()
    for ts, row in daily.iterrows():
        d = ts.date()
        frames.append(
            synthesise_day(
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                float(row["Volume"]) if "Volume" in row and pd.notna(row["Volume"]) else 0.0,
                d,
                bar_minutes,
                rng,
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).sort_index()


def normalise_intraday(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()
    out.index = to_ist(out.index)
    out["bar_source"] = source
    return out[["Open", "High", "Low", "Close", "Volume", "bar_source"]]


def merge_real_and_synthetic(daily: pd.DataFrame, real_5m: pd.DataFrame | None, bar_minutes: int = 5, seed: int = 42) -> pd.DataFrame:
    """Use Yahoo 5-minute bars where they exist; synthesise every earlier (and later-missing) session."""
    syn = synthesise_from_daily(daily, bar_minutes=bar_minutes, seed=seed)
    if real_5m is None or real_5m.empty:
        return syn
    real = normalise_intraday(real_5m, "yahoo_5m")
    real_dates = {ts.date() for ts in real.index}
    syn_kept = syn[~pd.Series(syn.index, index=syn.index).map(lambda t: t.date() in real_dates)]
    merged = pd.concat([syn_kept, real]).sort_index()
    return merged
