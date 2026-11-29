"""Train DQN, PPO or A2C with a small network so a demo finishes on a laptop CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_options_bot.agents.callbacks import EpisodeCsvCallback, make_checkpoint_callback
from rl_options_bot.config import load_config, resolve_path
from rl_options_bot.env.trading_env import OptionTradingEnv

ALGOS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}


def available_algos() -> list[str]:
    return list(ALGOS)


def make_env(tape, cfg, start=0, end=None, seed=0, apply_costs=True, apply_risk=True):
    def _thunk():
        env = OptionTradingEnv(
            tape, cfg, start=start, end=end, apply_costs=apply_costs, apply_risk=apply_risk
        )
        env.reset(seed=seed)
        return Monitor(env)

    return DummyVecEnv([_thunk])


def make_model(algo: str, env, cfg: dict, seed: int | None = None):
    algo = algo.lower()
    if algo not in ALGOS:
        raise ValueError(f"Unknown algo {algo}. Choose from {list(ALGOS)}")
    t = cfg["train"]
    seed = int(t["seed"] if seed is None else seed)
    arch = list(t["net_arch"])
    common = dict(seed=seed, verbose=0, policy="MlpPolicy")
    cls = ALGOS[algo]
    if algo == "dqn":
        return cls(
            env=env,
            learning_rate=float(t["learning_rate"]),
            buffer_size=20_000,
            learning_starts=500,
            batch_size=int(t["batch_size"]),
            policy_kwargs=dict(net_arch=arch),
            **common,
        )
    # PPO / A2C
    kwargs = dict(
        env=env,
        learning_rate=float(t["learning_rate"]),
        n_steps=int(t["n_steps"]),
        gamma=0.99,
        policy_kwargs=dict(net_arch=arch),
        **common,
    )
    if algo == "ppo":
        kwargs["batch_size"] = int(t["batch_size"])
    return cls(**kwargs)


def train_agent(
    tape,
    cfg: dict | None = None,
    algo: str = "ppo",
    timesteps: int | None = None,
    start: int = 0,
    end: int | None = None,
    tag: str = "demo",
    seed: int | None = None,
):
    cfg = cfg or load_config()
    algo = algo.lower()
    timesteps = int(timesteps or cfg["train"]["timesteps"]["demo"])
    seed = int(cfg["train"]["seed"] if seed is None else seed)
    env = make_env(tape, cfg, start=start, end=end, seed=seed)
    model = make_model(algo, env, cfg, seed=seed)
    models_dir = resolve_path(cfg, "models")
    results_dir = resolve_path(cfg, "results")
    ckpt_dir = models_dir / "checkpoints" / f"{algo}_{tag}"
    log_path = results_dir / "runs" / f"{algo}_{tag}_episodes.csv"
    callbacks = CallbackList(
        [
            make_checkpoint_callback(ckpt_dir, every=max(timesteps // 3, 1_000)),
            EpisodeCsvCallback(log_path),
        ]
    )
    model.learn(total_timesteps=timesteps, callback=callbacks, progress_bar=False)
    out = models_dir / f"{algo}_{tag}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    env.close()
    return model, out


def load_model(path: str | Path, env=None, algo: str | None = None):
    path = Path(path)
    name = (algo or path.stem.split("_")[0]).lower()
    if name not in ALGOS:
        # fall back: try each
        last_err = None
        for cls in ALGOS.values():
            try:
                return cls.load(str(path), env=env)
            except Exception as e:  # noqa: BLE001
                last_err = e
        raise RuntimeError(f"Could not load {path}: {last_err}")
    return ALGOS[name].load(str(path), env=env)


def greedy_action(model, obs) -> int:
    action, _ = model.predict(obs, deterministic=True)
    if isinstance(action, np.ndarray):
        action = int(action.reshape(-1)[0])
    return int(action)
