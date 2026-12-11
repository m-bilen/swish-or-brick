import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import FEATURES
from swish_or_brick.fatigue import block_spread, form_periods, make_rate_trend, quarter_shift


def make_table(made_of, n=80, sessions=("S1", "S2", "S3"), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in sessions:
        for k in range(1, n + 1):
            rows.append({"session_id": s, "shooter": "me", "shot_number": k,
                         "made": float(rng.random() < made_of(k))} | {f: float(k) for f in FEATURES})
    return pd.DataFrame(rows)


def test_make_rate_trend_finds_fatigue():
    result = make_rate_trend(make_table(lambda k: 0.9 - 0.01 * k), "me", n_shuffles=19, n_boot=20)
    assert result["points_per_100_shots"] < -40
    assert result["p"] == pytest.approx(0.1)


def test_quarter_shift_is_last_quarter_minus_first():
    result = quarter_shift(make_table(lambda k: 0.5), "me", n_boot=10)
    assert result["last_minus_first_quarter"].to_numpy() == pytest.approx([60.0] * len(FEATURES))


def test_block_spread_is_zero_when_every_block_matches_its_session():
    made = np.array([1, 0] * 20, dtype=float)
    assert block_spread(made, np.array(["S"] * 40), np.repeat([0, 1], 20)) == 0.0
    assert block_spread(np.repeat([1.0, 0.0], 20), np.array(["S"] * 40), np.repeat([0, 1], 20)) == pytest.approx(10.0)


def test_form_periods_finds_good_and_bad_stretches():
    result = form_periods(make_table(lambda k: 0.85 if (k - 1) // 20 % 2 == 0 else 0.15), "me", n_shuffles=19)
    assert result["ratio"] > 3
    assert result["p"] == pytest.approx(0.05)