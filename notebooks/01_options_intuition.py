"""Episode 2 companion: Black-Scholes intuition for a BANKNIFTY-like spot.

Run from the project root, with PYTHONPATH=src or the package installed:

    python notebooks/01_options_intuition.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_options_bot.options.pricing import black_scholes_price, greeks  # noqa: E402

SPOT = 63000
STRIKE = 63000
T = 30 / 365
R = 0.065
Q = 0.01
IV = 0.18


def main() -> None:
    call = black_scholes_price(SPOT, STRIKE, T, R, IV, "CE", Q)
    put = black_scholes_price(SPOT, STRIKE, T, R, IV, "PE", Q)
    print(f"Spot {SPOT}, 30-day ATM, IV {IV:.0%}")
    print(f"  CE mid (model): {call:.2f}")
    print(f"  PE mid (model): {put:.2f}")
    print("  call Greeks:", {k: round(v, 4) for k, v in greeks(SPOT, STRIKE, T, R, IV, "CE", Q).items()})
    print("  put  Greeks:", {k: round(v, 4) for k, v in greeks(SPOT, STRIKE, T, R, IV, "PE", Q).items()})
    print("These are model marks, not exchange quotes.")


if __name__ == "__main__":
    main()
