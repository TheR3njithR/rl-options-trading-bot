from __future__ import annotations

from rl_options_bot.live.loop import run_live_loop


def test_live_loop_replays(tape, cfg):
    end = min(180, len(tape))
    start = 0
    result = run_live_loop(tape, cfg, start=start, end=end)
    assert result.steps == end - start
    assert result.equity > 0
    assert isinstance(result.blotter, list)
    assert isinstance(result.alerts, list)
