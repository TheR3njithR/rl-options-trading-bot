"""Streamlit dashboard for backtest metrics, equity, blotter, and paper status."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from rl_options_bot.config import load_config, project_root, resolve_path

st.set_page_config(page_title="RL Options Bot — Research Desk", layout="wide")


def _first_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def main() -> None:
    cfg = load_config()
    root = project_root()
    results = resolve_path(cfg, "results")
    demo = results / "demo"

    st.title("RL Options Trading Bot — research desk")
    st.caption(
        "Educational research only. Option marks are Black-Scholes synthetics, not NSE trades. "
        "Nothing here is financial advice or a performance claim."
    )

    metrics_path = _first_existing([demo / "metrics.json", results / "metrics.json"])
    equity_path = _first_existing([demo / "equity.csv", results / "equity.csv"])
    trades_path = _first_existing([demo / "trades.csv", results / "trades.csv"])
    folds_path = _first_existing([demo / "folds.csv", results / "folds.csv"])
    chart_path = _first_existing([demo / "equity.png", results / "equity.png"])
    paper_path = _first_existing([demo / "paper_blotter.csv", results / "paper_blotter.csv"])

    if metrics_path is None:
        st.info("No results yet. Run `python scripts/run_demo.py` from the project root, then refresh.")
        st.write(f"Looking in `{demo}` and `{results}`.")
        return

    metrics = json.loads(metrics_path.read_text())
    cols = st.columns(4)
    keys = [
        ("total_return", "Total return (path)"),
        ("mean_fold_return", "Mean fold return"),
        ("max_drawdown", "Max drawdown"),
        ("n_trades", "Exits"),
    ]
    for col, (k, label) in zip(cols, keys):
        v = metrics.get(k)
        if isinstance(v, float):
            col.metric(label, f"{v:.2%}" if abs(v) < 10 else f"{v:.2f}")
        else:
            col.metric(label, "—" if v is None else str(v))

    with st.expander("All metrics (as measured)"):
        st.json(metrics)

    left, right = st.columns((2, 1))
    with left:
        st.subheader("Equity")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)
        elif equity_path:
            eq = pd.read_csv(equity_path, index_col=0, parse_dates=True)
            st.line_chart(eq)
        else:
            st.write("No equity file.")
    with right:
        st.subheader("Folds")
        if folds_path:
            st.dataframe(pd.read_csv(folds_path), hide_index=True)
        else:
            st.write("No folds file.")

    st.subheader("Trade blotter")
    if trades_path:
        st.dataframe(pd.read_csv(trades_path), hide_index=True, height=280)
    else:
        st.write("No trades.")

    st.subheader("Paper-trade blotter")
    if paper_path:
        st.dataframe(pd.read_csv(paper_path), hide_index=True, height=220)
    else:
        st.write("No paper blotter yet. Run `python scripts/paper_trade.py`.")

    st.caption(f"Project root: {root}")


if __name__ == "__main__":
    main()
