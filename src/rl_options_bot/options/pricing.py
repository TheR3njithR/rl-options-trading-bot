"""Black-Scholes-Merton European prices and Greeks.

Used in this project to SYNTHESISE option marks when historical chain
quotes are not available for free. These are model mids, not NSE trades.
"""

from __future__ import annotations

import math
from typing import Literal

from scipy.stats import norm

Side = Literal["CE", "PE"]

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _d1_d2(spot: float, strike: float, t: float, rate: float, div: float, iv: float) -> tuple[float, float]:
    t = max(float(t), 1e-6)
    iv = max(float(iv), 1e-6)
    spot = max(float(spot), 1e-8)
    strike = max(float(strike), 1e-8)
    vol_sqrt_t = iv * math.sqrt(t)
    d1 = (math.log(spot / strike) + (rate - div + 0.5 * iv * iv) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def black_scholes_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    iv: float,
    side: Side,
    dividend_yield: float = 0.0,
) -> float:
    """European option premium (per unit of index)."""
    d1, d2 = _d1_d2(spot, strike, t, rate, dividend_yield, iv)
    df_r = math.exp(-rate * max(t, 1e-6))
    df_q = math.exp(-dividend_yield * max(t, 1e-6))
    if side == "CE":
        price = spot * df_q * norm.cdf(d1) - strike * df_r * norm.cdf(d2)
    elif side == "PE":
        price = strike * df_r * norm.cdf(-d2) - spot * df_q * norm.cdf(-d1)
    else:
        raise ValueError(f"side must be CE or PE, got {side}")
    return float(max(price, 0.05))  # tick floor, educational


def implied_vol_smile(
    iv_atm: float,
    spot: float,
    strike: float,
    put_skew: float = 0.90,
    call_wing: float = 0.40,
    floor: float = 0.10,
    cap: float = 0.60,
) -> float:
    """Simple log-moneyness smile: richer IV for OTM puts than OTM calls."""
    spot = max(float(spot), 1e-8)
    m = math.log(max(float(strike), 1e-8) / spot)
    if m < 0:
        iv = iv_atm * (1.0 + put_skew * (-m))
    else:
        iv = iv_atm * (1.0 + call_wing * m)
    return float(min(max(iv, floor), cap))


def greeks(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    iv: float,
    side: Side,
    dividend_yield: float = 0.0,
) -> dict[str, float]:
    """Greeks per index unit. Vega and rho are per 1% (0.01) change. Theta is per day."""
    t = max(float(t), 1e-6)
    d1, d2 = _d1_d2(spot, strike, t, rate, dividend_yield, iv)
    df_r = math.exp(-rate * t)
    df_q = math.exp(-dividend_yield * t)
    nd1 = math.exp(-0.5 * d1 * d1) / _SQRT_2PI
    sqrt_t = math.sqrt(t)

    gamma = df_q * nd1 / (max(spot, 1e-8) * max(iv, 1e-6) * sqrt_t)
    vega_per_unit = spot * df_q * nd1 * sqrt_t          # per 1.0 vol
    vega = vega_per_unit / 100.0                         # per 1%
    theta_common = -spot * df_q * nd1 * iv / (2.0 * sqrt_t)

    if side == "CE":
        delta = df_q * norm.cdf(d1)
        theta_yr = theta_common - rate * strike * df_r * norm.cdf(d2) + dividend_yield * spot * df_q * norm.cdf(d1)
        rho = strike * t * df_r * norm.cdf(d2) / 100.0
    else:
        delta = -df_q * norm.cdf(-d1)
        theta_yr = theta_common + rate * strike * df_r * norm.cdf(-d2) - dividend_yield * spot * df_q * norm.cdf(-d1)
        rho = -strike * t * df_r * norm.cdf(-d2) / 100.0

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta_yr / 365.0),
        "vega": float(vega),
        "rho": float(rho),
        "price": black_scholes_price(spot, strike, t, rate, iv, side, dividend_yield),
    }


def atm_strike(spot: float, step: int = 100) -> int:
    return int(step * round(float(spot) / step))


def years_to_expiry(now, expiry, periods_per_year: float = 365.0 * 24 * 60) -> float:
    """Time to expiry in years from two timestamps. Floors at one 5-minute bar."""
    seconds = (expiry - now).total_seconds()
    years = seconds / (365.0 * 24 * 3600.0)
    return max(years, 5.0 / periods_per_year)
