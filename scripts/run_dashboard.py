#!/usr/bin/env python3
"""Launch the Streamlit research desk."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
app = ROOT / "src" / "rl_options_bot" / "dashboard" / "app.py"


def main() -> None:
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true"]
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
