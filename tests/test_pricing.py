from __future__ import annotations

from rl_options_bot.options.pricing import atm_strike, black_scholes_price, greeks, implied_vol_smile


def test_put_call_parity():
    s, k, t, r, q, iv = 50000.0, 50000.0, 30 / 365, 0.065, 0.01, 0.20
    call = black_scholes_price(s, k, t, r, iv, "CE", q)
    put = black_scholes_price(s, k, t, r, iv, "PE", q)
    # C - P = S e^{-qT} - K e^{-rT}
    import math

    lhs = call - put
    rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert abs(lhs - rhs) < 0.05


def test_call_delta_between_0_and_1():
    g = greeks(50000, 50000, 0.08, 0.065, 0.2, "CE", 0.01)
    assert 0.4 < g["delta"] < 0.7
    assert g["gamma"] > 0
    assert g["vega"] > 0
    p = greeks(50000, 50000, 0.08, 0.065, 0.2, "PE", 0.01)
    assert -0.7 < p["delta"] < -0.3


def test_atm_strike_rounding():
    assert atm_strike(63040, 100) == 63000
    assert atm_strike(63060, 100) == 63100


def test_smile_makes_otm_puts_richer():
    iv_atm = 0.20
    put = implied_vol_smile(iv_atm, 60000, 58000, put_skew=0.9, call_wing=0.4)
    call = implied_vol_smile(iv_atm, 60000, 62000, put_skew=0.9, call_wing=0.4)
    assert put > iv_atm
    assert call > iv_atm
    assert put > call
