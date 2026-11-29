"""Write metrics JSON, trade CSV, and an equity chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
            v = None
        out[k] = v
    return out


def write_report(result: dict, outdir: str | Path, title: str = "Walk-forward equity") -> dict[str, Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / "metrics.json"
    trades_path = outdir / "trades.csv"
    folds_path = outdir / "folds.csv"
    equity_path = outdir / "equity.csv"
    chart_path = outdir / "equity.png"

    metrics_path.write_text(json.dumps(_jsonable(result["summary"]), indent=2, default=str))
    if result.get("trades") is not None and len(result["trades"]):
        result["trades"].to_csv(trades_path, index=False)
    else:
        pd.DataFrame().to_csv(trades_path, index=False)
    if result.get("folds") is not None:
        result["folds"].to_csv(folds_path, index=False)
    eq = result.get("equity")
    if eq is not None and len(eq):
        eq.to_csv(equity_path, header=["equity"])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(eq.index, eq.values, color="#1f4e79", linewidth=1.2)
        ax.set_title(title)
        ax.set_ylabel("Equity (INR, paper)")
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(chart_path, dpi=140)
        plt.close(fig)
    return {
        "metrics": metrics_path,
        "trades": trades_path,
        "folds": folds_path,
        "equity": equity_path,
        "chart": chart_path,
    }
