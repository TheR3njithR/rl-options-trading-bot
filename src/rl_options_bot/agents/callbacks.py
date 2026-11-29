"""Checkpoints and a lightweight CSV episode log."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback


class EpisodeCsvCallback(BaseCallback):
    def __init__(self, path: str | Path, verbose: int = 0):
        super().__init__(verbose)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        dones = self.locals.get("dones")
        if dones is None:
            return True
        for i, done in enumerate(dones):
            if done and i < len(infos):
                info = infos[i] or {}
                self.rows.append(
                    {
                        "timesteps": int(self.num_timesteps),
                        "equity": info.get("equity"),
                        "halted": info.get("halted"),
                    }
                )
        return True

    def _on_training_end(self) -> None:
        if self.rows:
            pd.DataFrame(self.rows).to_csv(self.path, index=False)


def make_checkpoint_callback(dirpath: str | Path, every: int = 5_000) -> CheckpointCallback:
    Path(dirpath).mkdir(parents=True, exist_ok=True)
    return CheckpointCallback(save_freq=every, save_path=str(dirpath), name_prefix="ckpt")
