from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_options_bot.config import load_config
from rl_options_bot.data.pipeline import build_dataset
from rl_options_bot.features.state import add_features


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def tape(cfg):
    # ~3 weeks of 5-minute bars is enough for unit tests and a tiny train.
    df = build_dataset(cfg, prefer="fixture", max_days=21)
    return add_features(df)


@pytest.fixture(scope="session")
def tape_long(cfg):
    df = build_dataset(cfg, prefer="fixture", max_days=90)
    return add_features(df)
