from __future__ import annotations

from rl_options_bot.data.bars import synthesise_day
from rl_options_bot.data.fetch_index import load_fixture
import numpy as np
import pandas as pd


def test_daily_fixture_loads():
    df = load_fixture("daily")
    assert len(df) > 1000
    assert {"Open", "High", "Low", "Close"}.issubset(df.columns)
    # Last fixture close around late Nov 2026
    assert df["Close"].iloc[-1] > 10000


def test_synthetic_day_respects_ohlc():
    rng = np.random.default_rng(0)
    d = pd.Timestamp("2026-11-02").date()
    o, h, l, c = 60000.0, 60500.0, 59700.0, 60200.0
    df = synthesise_day(o, h, l, c, 1000, d, 5, rng)
    assert len(df) == 75
    assert abs(df["Open"].iloc[0] - o) < 1e-6
    assert abs(df["Close"].iloc[-1] - c) < 1e-6
    assert df["High"].max() >= h - 1e-6
    assert df["Low"].min() <= l + 1e-6
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-8).all()
    assert df["bar_source"].eq("synthetic_5m").all()


def test_tape_has_sources_and_expiry(tape):
    assert "bar_source" in tape.columns
    assert tape["bar_source"].isin(["yahoo_5m", "synthetic_5m"]).all()
    assert tape["tte_years"].min() > 0
    assert (tape["atm_strike"] % 100 == 0).all()
    assert len(tape) > 200
