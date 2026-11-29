from __future__ import annotations

import numpy as np

from rl_options_bot.env.trading_env import ACTION_BUY_CE, ACTION_EXIT, ACTION_HOLD, OptionTradingEnv
from rl_options_bot.features.state import observation_size

def _first_open_idx(tape):
    for i, ts in enumerate(tape.index):
        local = ts.tz_convert("Asia/Kolkata") if getattr(ts, "tzinfo", None) else ts
        if local.strftime("%H:%M") == "09:15":
            return i
    return 0



def test_reset_and_hold(tape, cfg):
    env = OptionTradingEnv(tape, cfg, start=0, end=min(200, len(tape)))
    obs, info = env.reset(seed=0)
    assert obs.shape == (observation_size(),)
    assert np.isfinite(obs).all()
    obs2, reward, term, trunc, info = env.step(ACTION_HOLD)
    assert obs2.shape == obs.shape
    assert isinstance(reward, float)


def test_buy_and_exit_changes_equity(tape, cfg):
    start = _first_open_idx(tape)
    env = OptionTradingEnv(tape, cfg, start=start, end=min(start + 200, len(tape)), apply_risk=False)
    env.reset(seed=1)
    start_eq = env._equity()
    env.step(ACTION_BUY_CE)
    assert env.lots == 1
    assert env.side == "CE"
    assert env._equity() <= start_eq  # costs + slippage
    # hold a few bars
    for _ in range(5):
        env.step(ACTION_HOLD)
    env.step(ACTION_EXIT)
    assert env.lots == 0
    assert any(t["action"] == "EXIT" for t in env.trade_log)


def test_flattens_at_end_of_session(tape, cfg):
    # Find a session start and walk to flatten
    env = OptionTradingEnv(tape, cfg, start=0, end=min(400, len(tape)), apply_risk=False)
    env.reset()
    bought = False
    flattened = False
    done = False
    while not done:
        row = env._row()
        # buy on first morning bar of a session if flat
        if (not bought) and env.lots == 0 and str(row.name)[11:16] == "09:15":
            obs, r, term, trunc, info = env.step(ACTION_BUY_CE)
            bought = env.lots == 1
        else:
            obs, r, term, trunc, info = env.step(ACTION_HOLD)
        if bought and any(t.get("reason") == "flatten_clock" for t in env.trade_log):
            flattened = True
            break
        done = term or trunc
    assert bought, "should have entered a CE"
    assert flattened, "should have flattened at 15:15"
    assert env.lots == 0
