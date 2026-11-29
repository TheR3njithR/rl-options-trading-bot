from __future__ import annotations

from rl_options_bot.agents.train import available_algos, make_env, make_model, train_agent


def test_factory_builds_all_algos(tape, cfg, tmp_path, monkeypatch):
    assert set(available_algos()) == {"dqn", "ppo", "a2c"}
    env = make_env(tape, cfg, start=0, end=min(250, len(tape)), seed=0)
    for algo in available_algos():
        model = make_model(algo, env, cfg, seed=0)
        assert model is not None
    env.close()


def test_short_ppo_train(tape, cfg, tmp_path, monkeypatch):
    # Point artefacts at a temp dir
    cfg = {**cfg, "paths": {**cfg["paths"], "models": str(tmp_path / "models"), "results": str(tmp_path / "results")}}
    end = min(400, len(tape))
    model, path = train_agent(
        tape, cfg, algo="ppo", timesteps=int(cfg["train"]["timesteps"]["test"]), start=0, end=end, tag="test"
    )
    assert path.exists()
    obs, _ = __import__("rl_options_bot.env.trading_env", fromlist=["OptionTradingEnv"]).OptionTradingEnv(
        tape, cfg, start=0, end=end
    ).reset()
    action, _ = model.predict(obs, deterministic=True)
    assert int(action.reshape(-1)[0]) in range(4)
