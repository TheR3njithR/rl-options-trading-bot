"""Educational Indian F&O-style frictional costs.

Figures are estimates in config/default.yaml (as_of: 2026-11).
They are not a tax opinion and must be re-checked against broker contract notes.
"""

from __future__ import annotations


def turnover(premium: float, lot_size: int, lots: int) -> float:
    return abs(float(premium) * int(lot_size) * int(lots))


def fill_price(mid: float, side: str, slippage_frac: float) -> float:
    """side is 'buy' or 'sell' from the trader's point of view."""
    mid = max(float(mid), 0.05)
    slip = mid * float(slippage_frac)
    return mid + slip if side == "buy" else max(mid - slip, 0.05)


def transaction_charges(premium: float, lot_size: int, lots: int, is_buy: bool, cfg: dict) -> dict[str, float]:
    """Return a breakdown and the total debit (always >= 0) for one fill."""
    c = cfg["costs"]
    prem_turn = turnover(premium, lot_size, lots)
    brokerage = float(c["brokerage_per_order"])
    stt = prem_turn * float(c["stt_sell_on_premium"]) if not is_buy else 0.0
    stamp = prem_turn * float(c["stamp_duty_buy_on_premium"]) if is_buy else 0.0
    exchange = prem_turn * float(c["exchange_on_premium"])
    sebi = prem_turn * float(c["sebi_on_premium"])
    gst = (brokerage + exchange + sebi) * float(c["gst_on_fees"])
    total = brokerage + stt + stamp + exchange + sebi + gst
    return {
        "brokerage": brokerage,
        "stt": stt,
        "stamp": stamp,
        "exchange": exchange,
        "sebi": sebi,
        "gst": gst,
        "total": float(total),
        "premium_turnover": prem_turn,
    }


def apply_fill(mid: float, lot_size: int, lots: int, is_buy: bool, cfg: dict) -> tuple[float, dict]:
    """Return (traded_price, charges_dict)."""
    side = "buy" if is_buy else "sell"
    px = fill_price(mid, side, cfg["costs"]["slippage_frac"])
    charges = transaction_charges(px, lot_size, lots, is_buy, cfg)
    charges["traded_price"] = px
    return px, charges
