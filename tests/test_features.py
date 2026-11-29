from __future__ import annotations

import numpy as np

from rl_options_bot.features.state import FEATURE_NAMES, feature_vector, observation_size


def test_feature_vector_shape(tape):
    row = tape.iloc[50]
    v = feature_vector(row)
    assert v.shape == (observation_size(),)
    assert v.shape[0] == len(FEATURE_NAMES)
    assert np.isfinite(v).all()


def test_rsi_is_scaled(tape):
    # rsi_14 is stored as 0-1
    assert tape["rsi_14"].between(-0.01, 1.01).all()
