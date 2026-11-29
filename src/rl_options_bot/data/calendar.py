"""BANKNIFTY expiry and session helpers.

As of November 2026, BANKNIFTY options are monthly only and expire on
the last Tuesday of the month (previous trading day if that Tuesday is
a holiday). Weekly BANKNIFTY contracts are not listed.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

IST = "Asia/Kolkata"


def last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """weekday: Mon=0 ... Sun=6. Last occurrence in the month."""
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def last_tuesday_of_month(year: int, month: int) -> date:
    return last_weekday_of_month(year, month, weekday=1)


def previous_trading_day(d: date, trading_days: set[date]) -> date:
    cur = d
    for _ in range(15):
        if cur in trading_days:
            return cur
        cur -= timedelta(days=1)
    return d


def monthly_expiry_on_or_after(d: date, trading_days: set[date]) -> date:
    """Current monthly expiry as of calendar date d (session date)."""
    cand = last_tuesday_of_month(d.year, d.month)
    cand = previous_trading_day(cand, trading_days)
    if d <= cand:
        return cand
    # already past this month's expiry — roll to next month
    if d.month == 12:
        cand = last_tuesday_of_month(d.year + 1, 1)
    else:
        cand = last_tuesday_of_month(d.year, d.month + 1)
    return previous_trading_day(cand, trading_days)


def trading_days_from_index(index: pd.DatetimeIndex) -> set[date]:
    return {pd.Timestamp(ts).date() for ts in pd.DatetimeIndex(index)}


def session_date(ts: pd.Timestamp) -> date:
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST)
    return ts.date()


def combine_session(d: date, hhmm: str, tz=IST) -> pd.Timestamp:
    h, m = (int(x) for x in hhmm.split(":"))
    return pd.Timestamp(datetime.combine(d, time(h, m)), tz=tz)


def is_at_or_after(ts: pd.Timestamp, hhmm: str) -> bool:
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST)
    h, m = (int(x) for x in hhmm.split(":"))
    return (ts.hour, ts.minute) >= (h, m)
