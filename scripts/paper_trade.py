#!/usr/bin/env python3
"""Replay recent bars through the live loop and the paper broker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_options_bot.agents.train import load_model  # noqa: E402
from rl_options_bot.config import load_config, resolve_path  # noqa: E402
from rl_options_bot.data.pipeline import load_or_build_dataset  # noqa: E402
from rl_options_bot.features.state import add_features  # noqa: E402
from rl_options_bot.live.loop import run_live_loop  # noqa: E402
from rl_options_bot.monitoring.alerts import AlertSink  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="")
    p.add_argument("--bars", type=int, default=None)
    p.add_argument("--max-days", type=int, default=180)
    args = p.parse_args()
    cfg = load_config()
    tape = add_features(load_or_build_dataset(cfg, prefer="fixture", max_days=args.max_days))
    n = int(args.bars or cfg["paper"]["replay_bars"])
    start = max(0, len(tape) - n)
    model = load_model(args.model) if args.model else None
    outdir = resolve_path(cfg, "results") / "demo"
    outdir.mkdir(parents=True, exist_ok=True)
    alerts = AlertSink(path=outdir / "alerts.jsonl")
    result = run_live_loop(tape, cfg, model=model, start=start, end=len(tape), alerts=alerts)
    blotter = pd.DataFrame(result.blotter)
    path = outdir / "paper_blotter.csv"
    blotter.to_csv(path, index=False)
    summary = {
        "steps": result.steps,
        "equity": result.equity,
        "halted": result.halted,
        "fills": len(result.blotter),
        "alerts": len(result.alerts),
    }
    (outdir / "paper_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    print("wrote", path)


if __name__ == "__main__":
    main()
