import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import FEATURES
from swish_or_brick.results import a1a, a1b, bootstrap_samples, gain_from_scores, interval


def fake_table(seed=1, n_sessions=4, per_session=60, effect=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for shooter in ["mehmet", "father"]:
        for s in range(n_sessions):
            for k in range(per_session):
                values = {name: rng.normal() for name in FEATURES}
                made = rng.random() < 1 / (1 + np.exp(-effect * values["elbow"]))
                rows.append({"session_id": f"S0{s + 3}", "shooter": shooter, "shot_number": k + 1,
                             "made": float(made)} | values)
    return pd.DataFrame(rows)


def test_bootstrap_keeps_the_number_of_blocks_in_each_session():
    groups = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5, 6])]
    sessions = np.array(["A", "A", "A", "A", "B", "B", "B"])
    for idx in bootstrap_samples(groups, sessions, n=20):
        assert (sessions[idx] == "A").sum() == 4
        assert (sessions[idx] == "B").sum() == 3


def test_interval_covers_a_constant_statistic():
    groups = [np.array([0, 1]), np.array([2, 3])]
    assert interval(lambda idx: 0.5, groups, np.array(["A"] * 4), n=10) == (0.5, 0.5)


def test_gain_from_scores_is_mechanics_minus_baseline():
    made = np.array([0, 1, 0, 1])
    sessions = np.array(["A"] * 4)
    assert gain_from_scores(made, np.array([0.1, 0.9, 0.2, 0.8]), np.array([0.5] * 4), sessions) == pytest.approx(0.5)


def test_a1a_reports_everything_and_finds_a_strong_effect():
    result = a1a(fake_table(effect=3.0), "mehmet", n_shuffles=19, n_boot=50)
    assert result["shots"] == 240 and result["left_out"] == 0
    assert result["gain"] > 0.2 and result["low"] <= result["gain"] <= result["high"]
    assert result["p"] == pytest.approx(0.05)
    assert set(["gain_30fps", "gain_60fps", "auc_forest", "log_loss_mechanics"]) <= set(result)


def test_a1b_has_one_row_per_feature_with_holm_and_the_centered_run():
    table = fake_table()
    result = a1b(table, table, "father", n_shuffles=19, n_boot=20)
    assert result["feature"].tolist() == FEATURES
    assert {"holm", "p_centered", "holds", "sessions_better", "range_low"} <= set(result.columns)