from __future__ import annotations

from datetime import date

from rl_options_bot.data.calendar import last_tuesday_of_month, monthly_expiry_on_or_after


def test_last_tuesday_nov_2026():
    # 24 Nov 2026 is a Tuesday but also listed as a holiday in public calendars;
    # the raw last Tuesday is still the 24th — holiday adjustment needs a trading-day set.
    assert last_tuesday_of_month(2026, 12) == date(2026, 12, 29)
    assert last_tuesday_of_month(2026, 11) == date(2026, 11, 24)


def test_holiday_rolls_to_previous_trading_day():
    trading = {date(2026, 11, 23), date(2026, 11, 25)}  # 24th missing
    # date before expiry in November
    exp = monthly_expiry_on_or_after(date(2026, 11, 10), trading)
    assert exp == date(2026, 11, 23)


def test_rolls_to_next_month_after_expiry():
    trading = {date(2026, 12, 29), date(2026, 11, 24)}
    exp = monthly_expiry_on_or_after(date(2026, 11, 25), trading)
    assert exp == date(2026, 12, 29)
