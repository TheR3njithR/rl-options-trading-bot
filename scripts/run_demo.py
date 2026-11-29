#!/usr/bin/env python3
"""End-to-end demo: tape → small DQN/PPO/A2C trains → walk-forward → paper replay.

This is what Episode 18 runs on screen. It is deliberately short, not a
full research budget. Numbers are reported as measured.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_options_bot.agents.train import train_agent  # noqa: E402
from rl_options_bot.backtest.report import write_report  # noqa: E402
from rl_options_bot.backtest.walk_forward import rsi_momentum_policy, walk_forward  # noqa: E402
from rl_options_bot.config import load_config, resolve_path  # noqa: E402
from rl_options_bot.data.pipeline import load_or_build_dataset  # noqa: E402
from rl_options_bot.features.state import add_features  # noqa: E402
from rl_options_bot.live.loop import run_live_loop  # noqa: E402
from rl_options_bot.monitoring.alerts import AlertSink  # noqa: E402


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    # A recent window keeps the demo on a laptop CPU. Walk-forward still gets
    # several thousand 5-minute bars (real Yahoo bars plus a little synthetic).
    tape = add_features(load_or_build_dataset(cfg, prefer="fixture", max_days=150, force=True))
    print(f"tape bars={len(tape)} {tape.index[0]} -> {tape.index[-1]}")
    print(tape["bar_source"].value_counts().to_string())

    # Train on the first 70% of the tape so the walk-forward test windows
    # are not a pure in-sample score for the saved models.
    cut = int(len(tape) * 0.70)
    timesteps = int(cfg["train"]["timesteps"]["demo"])
    models = {}
    for algo in cfg["train"]["algorithms"]:
        print(f"\n=== training {algo} ({timesteps} steps, bars 0:{cut}) ===")
        model, path = train_agent(tape, cfg, algo=algo, timesteps=timesteps, start=0, end=cut, tag="demo")
        models[algo] = (model, path)
        print("saved", path)

    outdir = resolve_path(cfg, "results") / "demo"
    all_summaries = {}
    # Baseline first
    print("\n=== walk-forward: rsi_momentum baseline ===")
    base = walk_forward(tape, cfg, policy=rsi_momentum_policy, algo_name="rsi_momentum")
    write_report(base, outdir / "baseline", title="Walk-forward equity — RSI baseline")
    all_summaries["rsi_momentum"] = base["summary"]
    print(base["summary"])

    # Default displayed report is PPO (the series lead), plus the others.
    primary = None
    for algo, (model, _path) in models.items():
        print(f"\n=== walk-forward: {algo} ===")
        result = walk_forward(tape, cfg, model=model, algo_name=algo)
        dest = outdir if algo == "ppo" else outdir / algo
        write_report(result, dest, title=f"Walk-forward equity — {algo}")
        all_summaries[algo] = result["summary"]
        print(result["summary"])
        if algo == "ppo":
            primary = (model, result)

    print("\n=== paper replay (last bars, PPO if available) ===")
    model = primary[0] if primary else None
    n = int(cfg["paper"]["replay_bars"])
    start = max(0, len(tape) - n)
    alerts = AlertSink(path=outdir / "alerts.jsonl")
    loop = run_live_loop(tape, cfg, model=model, start=start, end=len(tape), alerts=alerts)
    import pandas as pd

    pd.DataFrame(loop.blotter).to_csv(outdir / "paper_blotter.csv", index=False)
    paper = {"steps": loop.steps, "equity": loop.equity, "halted": loop.halted, "fills": len(loop.blotter)}
    (outdir / "paper_summary.json").write_text(json.dumps(paper, indent=2, default=str))
    (outdir / "all_summaries.json").write_text(json.dumps(all_summaries, indent=2, default=str))
    print(paper)
    print(f"\nDone in {time.time() - t0:.1f}s. Results in {outdir}")


if __name__ == "__main__":
    main()
