import numpy as np
import pandas as pd
import pytest

from swish_or_brick.consistency import (consistency, mahalanobis, mean_abs, model_rows, other_session_z, robust_z,
                                        shooter_session_z, two_sided_test)
from swish_or_brick.evaluate import block_groups
from swish_or_brick.features import FEATURES


def test_robust_z_uses_median_and_scaled_mad():
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    assert robust_z(values, values)[3] == pytest.approx(1 / 1.4826)


def fake_table(seed=1, sessions=("S01", "S02", "S03"), per_session=60, effect=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for shooter in ["mehmet", "father"]:
        for s in sessions:
            for k in range(per_session):
                values = {name: rng.normal() for name in FEATURES}
                made = rng.random() < 0.5 - effect * abs(values["elbow"])
                rows.append({"session_id": s, "shooter": shooter, "shot_number": k + 1, "made": float(made)} | values)
    return pd.DataFrame(rows)


def test_shooter_session_z_is_centered_in_each_group():
    table = fake_table()
    z = shooter_session_z(table)
    medians = z.groupby([table["session_id"], table["shooter"]])["elbow"].median()
    assert np.allclose(medians, 0.0)


def test_other_session_z_ignores_its_own_session():
    table = fake_table()
    table.loc[(table["session_id"] == "S01") & (table["shooter"] == "mehmet"), "elbow"] += 100.0
    z = other_session_z(table)
    own = (table["session_id"] == "S01") & (table["shooter"] == "mehmet")
    assert (z.loc[own, "elbow"] > 20).all()


def test_mean_abs_is_missing_when_a_feature_is_missing():
    z = pd.DataFrame({name: [1.0, -1.0] for name in FEATURES})
    z.loc[1, "knee_bend"] = np.nan
    assert mean_abs(z).iloc[0] == pytest.approx(1.0)
    assert np.isnan(mean_abs(z).iloc[1])


def test_mahalanobis_skips_groups_with_too_few_complete_shots():
    table = fake_table()
    small = (table["session_id"] == "S01") & (table["shooter"] == "father")
    table.loc[small & (table["shot_number"] > 10), "knee_bend"] = np.nan
    distance = mahalanobis(table)
    assert distance[small].isna().all()
    assert distance[~small].notna().all()


def test_model_rows_count_the_shots_left_out():
    table = fake_table()
    measure = pd.Series(1.0, index=table.index)
    measure.iloc[:5] = np.nan
    data = model_rows(table, measure)
    assert len(data["made"]) == len(table) - 5 and data["left_out"] == 5
    assert data["terms"].shape[1] == 6


def test_two_sided_test_counts_both_tails():
    groups = block_groups(np.array(["a"] * 10))
    observed, p = two_sided_test(lambda v: -float(v[0]), np.arange(10.0), groups, n=99)
    assert observed == 0.0
    assert p == pytest.approx(1.0)


def test_consistency_finds_a_planted_cost_of_unusual_shots():
    table = fake_table(effect=0.25)
    result = consistency(table, shooter_session_z(table)["elbow"].abs(), "elbow", n_shuffles=19, n_boot=50)
    assert result["effect_per_sd"] < -0.05
    assert result["low"] <= result["effect_per_sd"] <= result["high"]
    assert result["p"] == pytest.approx(0.05)