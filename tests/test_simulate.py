import numpy as np
import pandas as pd
import pytest

from swish_or_brick.simulate import (detection_rate, draw, planted_probability, repeat_sessions, shots_needed,
                                     smallest_effect, top_fifth)


def test_top_fifth_marks_a_fifth():
    assert top_fifth(np.arange(100.0)).sum() == 20


def test_planted_probability_keeps_each_session_rate_and_adds_d():
    sessions = np.array(["A"] * 10 + ["B"] * 10)
    made = np.array([1, 0] * 5 + [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    top = np.array([True, True] + [False] * 8 + [True] * 5 + [False] * 5)
    p = planted_probability(sessions, made, top, 0.1)
    assert p[:10].mean() == pytest.approx(0.5)
    assert p[10:].mean() == pytest.approx(0.3)
    assert p[0] - p[2] == pytest.approx(0.1)
    assert p[10] - p[15] == pytest.approx(0.1)


def test_detection_rate_counts_data_sets_above_the_cutoff():
    rng = np.random.default_rng(0)
    assert detection_rate(np.mean, np.ones(50), 0.5, 10, rng) == 1.0
    assert detection_rate(np.mean, np.zeros(50), 0.5, 10, rng) == 0.0


def test_smallest_effect_interpolates_to_80_percent():
    assert smallest_effect([0, 4, 8, 12], [0.05, 0.4, 0.7, 0.9]) == pytest.approx(10.0)
    assert np.isnan(smallest_effect([0, 4, 8], [0.05, 0.3, 0.6]))

def test_draw_matches_the_probability_on_average():
    made = draw(np.full(10_000, 0.3), np.random.default_rng(0))
    assert set(np.unique(made)) == {0, 1}
    assert made.mean() == pytest.approx(0.3, abs=0.02)

def test_repeat_sessions_copies_every_row_and_keeps_its_session():
    rows = pd.DataFrame({"session_id": ["A", "B"], "made": [1.0, 0.0]})
    copied = repeat_sessions(rows, 3)
    assert len(copied) == 6
    assert copied["session_id"].tolist() == ["A", "B"] * 3


def test_shots_needed_interpolates_on_shots():
    result = pd.DataFrame({"d": [10, 10, 10], "shots": [1000, 2000, 4000], "power": [0.3, 0.6, 1.0]})
    assert shots_needed(result, 10, "power") == pytest.approx(3000.0)