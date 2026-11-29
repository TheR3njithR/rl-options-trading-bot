"""Structured-enough file + console logging."""

from __future__ import annotations

import logging
from pathlib import Path

_configured = False


def setup_logging(log_dir: str | Path | None = None, level: int = logging.INFO) -> Path | None:
    global _configured
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    path = None
    if log_dir is not None:
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path / "rl_options_bot.log"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
        force=not _configured,
    )
    _configured = True
    return path


def get_logger(name: str = "rl_options_bot") -> logging.Logger:
    if not _configured:
        setup_logging()
    return logging.getLogger(name)
