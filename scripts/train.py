#!/usr/bin/env python3
"""Train DQN, PPO or A2C on a slice of the research tape."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_options_bot.agents.train import train_agent  # noqa: E402
from rl_options_bot.config import load_config  # noqa: E402
from rl_options_bot.data.pipeline import load_or_build_dataset  # noqa: E402
from rl_options_bot.features.state import add_features  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo", "a2c"], default="ppo")
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--max-days", type=int, default=180)
    p.add_argument("--tag", default="demo")
    args = p.parse_args()
    cfg = load_config()
    tape = add_features(load_or_build_dataset(cfg, prefer="fixture", max_days=args.max_days))
    model, path = train_agent(tape, cfg, algo=args.algo, timesteps=args.timesteps, tag=args.tag)
    print(f"saved {path} algo={args.algo} timesteps={args.timesteps or cfg['train']['timesteps']['demo']}")
    del model


if __name__ == "__main__":
    main()
