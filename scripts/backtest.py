#!/usr/bin/env python3
"""Walk-forward backtest a saved model or the RSI baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_options_bot.agents.train import load_model  # noqa: E402
from rl_options_bot.backtest.report import write_report  # noqa: E402
from rl_options_bot.backtest.walk_forward import rsi_momentum_policy, walk_forward  # noqa: E402
from rl_options_bot.config import load_config, resolve_path  # noqa: E402
from rl_options_bot.data.pipeline import load_or_build_dataset  # noqa: E402
from rl_options_bot.features.state import add_features  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="", help="Path to a saved SB3 zip. Empty = RSI baseline.")
    p.add_argument("--algo", default="baseline")
    p.add_argument("--max-days", type=int, default=400)
    p.add_argument("--out", default="")
    args = p.parse_args()
    cfg = load_config()
    tape = add_features(load_or_build_dataset(cfg, prefer="fixture", max_days=args.max_days))
    model = load_model(args.model, algo=None) if args.model else None
    name = args.algo if args.model else "rsi_momentum"
    result = walk_forward(tape, cfg, model=model, policy=None if model else rsi_momentum_policy, algo_name=name)
    out = Path(args.out) if args.out else resolve_path(cfg, "results") / "demo"
    paths = write_report(result, out, title=f"Walk-forward equity — {name}")
    print("summary:", result["summary"])
    print("wrote", {k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    main()
