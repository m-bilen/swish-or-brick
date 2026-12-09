import numpy as np
import pandas as pd
import pytest

from swish_or_brick.best_range import (best_bin, bin_edges, holm, in_chosen_bin, range_data, range_gain,
                                       range_on_all_sessions, session_centered, sessions_better)


def test_bin_edges_split_into_equal_counts():
    bins = np.digitize(np.arange(100.0), bin_edges(np.arange(100.0)))
    assert np.bincount(bins).tolist() == [20, 20, 20, 20, 20]


def test_best_bin_takes_the_highest_rate_and_breaks_ties_toward_the_middle():
    bin_of = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    assert best_bin(bin_of, np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0])) == 3
    assert best_bin(bin_of, np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1])) == 2


def fake_table(effect=0.0, seed=1, n_sessions=4, per_session=100):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        for k in range(per_session):
            x = rng.normal()
            made = rng.random() < 0.5 + (effect if x > 0.84 else 0.0)
            rows.append({"session_id": f"S{s}", "shooter": "me", "shot_number": k + 1, "made": float(made), "f": x})
    return pd.DataFrame(rows)


def test_held_out_outcomes_do_not_choose_the_bin():
    data = range_data(fake_table(), "me", "f")
    made = data["made"].copy()
    before = in_chosen_bin(data, made)
    held_out = data["sessions"] == "S0"
    made[held_out] = 1 - made[held_out]
    assert (in_chosen_bin(data, made)[held_out] == before[held_out]).all()


def test_range_gain_finds_a_planted_top_bin():
    strong = range_data(fake_table(effect=0.35), "me", "f")
    assert range_gain(strong, strong["made"]) > 0.2
    assert sessions_better(strong, strong["made"]) == 4
    low, high = range_on_all_sessions(strong, strong["made"])
    assert high == np.inf and 0.6 < low < 1.1


def test_holm_steps_down():
    assert holm([0.001, 0.02, 0.04]).tolist() == [True, True, True]
    assert holm([0.02, 0.02, 0.02]).tolist() == [False, False, False]
    assert holm([0.04, 0.001, 0.03]).tolist() == [False, True, False]


def test_session_centered_subtracts_the_session_median_of_both_shooters():
    table = pd.DataFrame({"session_id": ["A", "A", "A", "B"], "f": [1.0, 2.0, 6.0, 5.0]})
    assert session_centered(table, ["f"])["f"].tolist() == [-1.0, 0.0, 4.0, 0.0]