from __future__ import annotations

from rl_options_bot.backtest.metrics import compute_metrics
from rl_options_bot.backtest.report import write_report
from rl_options_bot.backtest.walk_forward import rsi_momentum_policy, walk_forward
import pandas as pd


def test_metrics_drawdown():
    eq = pd.Series([100.0, 110.0, 90.0, 95.0], index=pd.RangeIndex(4))
    m = compute_metrics(eq, starting_equity=100.0)
    assert abs(m["total_return"] - (-0.05)) < 1e-9
    assert abs(m["max_drawdown"] - (90 / 110 - 1.0)) < 1e-9


def test_walk_forward_baseline(tape_long, cfg, tmp_path):
    # Shrink windows so a 90-day tape still produces folds
    cfg = {**cfg, "backtest": {**cfg["backtest"], "train_bars": 400, "test_bars": 150, "min_folds": 2}}
    result = walk_forward(tape_long, cfg, policy=rsi_momentum_policy, algo_name="rsi_momentum")
    assert result["summary"]["n_folds"] >= 1
    assert "total_return" in result["summary"]
    paths = write_report(result, tmp_path, title="test")
    assert paths["metrics"].exists()
    assert paths["chart"].exists()
