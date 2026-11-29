#!/usr/bin/env python3
"""Build (or refresh) the research tape from fixtures or Yahoo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_options_bot.config import load_config  # noqa: E402
from rl_options_bot.data.pipeline import load_or_build_dataset  # noqa: E402
from rl_options_bot.features.state import add_features  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prefer", choices=["fixture", "yahoo"], default="fixture")
    p.add_argument("--max-days", type=int, default=400, help="Trim to the most recent N calendar days. 0 = full history.")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    cfg = load_config()
    max_days = None if args.max_days == 0 else args.max_days
    tape = load_or_build_dataset(cfg, prefer=args.prefer, max_days=max_days, force=args.force or True)
    tape = add_features(tape)
    print(f"bars={len(tape)} start={tape.index[0]} end={tape.index[-1]}")
    print(tape["bar_source"].value_counts().to_string())
    print(tape.tail(3))


if __name__ == "__main__":
    main()
