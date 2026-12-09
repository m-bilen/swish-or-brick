import numpy as np
import pandas as pd
import pytest

from swish_or_brick.evaluate import (auc_gain, block_groups, block_ids, block_test, held_out_scores, model_data,
                                     session_auc, shuffle_within)


def test_blocks_of_20_per_session_and_shooter():
    table = pd.DataFrame({"session_id": ["S1"] * 45 + ["S1"] * 5, "shooter": ["me"] * 45 + ["dad"] * 5,
                          "shot_number": list(range(1, 46)) + list(range(1, 6))})
    ids = block_ids(table)
    assert ids[0] == ids[19] != ids[20]
    assert ids[40] == "S1/me/2"
    assert ids[45] == "S1/dad/0"
    assert len(block_groups(ids)) == 4


def test_shuffle_keeps_each_value_inside_its_block():
    values = np.arange(40)
    groups = block_groups(np.array(["a"] * 20 + ["b"] * 20))
    out = shuffle_within(values, groups, np.random.default_rng(0))
    assert sorted(out[:20]) == list(range(20))
    assert sorted(out[20:]) == list(range(20, 40))
    assert not (out == values).all()


def test_session_auc_is_weighted_by_shots_and_skips_one_class_sessions():
    made = np.array([0, 1, 0, 1, 1, 0, 1, 1, 1])
    score = np.array([0.1, 0.9, 0.2, 0.8, 0.1, 0.9, 0.5, 0.6, 0.7])
    sessions = np.array(["A", "A", "A", "A", "B", "B", "C", "C", "C"])
    assert session_auc(made, score, sessions) == pytest.approx((1.0 * 4 + 0.0 * 2) / 6)

def fake_table(n_sessions=4, per_session=60, effect=0.0, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        for k in range(per_session):
            x = rng.normal()
            made = rng.random() < 1 / (1 + np.exp(-effect * x))
            rows.append({"session_id": f"S{s}", "shooter": "me", "shot_number": k + 1, "made": float(made), "f": x})
    return pd.DataFrame(rows)


def test_held_out_scores_never_train_on_the_held_out_session():
    seen = []

    class Spy:
        def fit(self, x, y):
            seen.append(set(x[:, 0]))
            return self

        def predict_proba(self, x):
            return np.column_stack([np.zeros(len(x)), np.ones(len(x))])

    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    sessions = np.array(["A", "A", "B", "B"])
    held_out_scores(x, np.array([0, 1, 0, 1]), sessions, make_model=Spy)
    assert seen == [{3.0, 4.0}, {1.0, 2.0}]


def test_model_data_leaves_out_missing_features_and_counts_them():
    table = fake_table()
    table.loc[3, "f"] = np.nan
    table.loc[5, "made"] = np.nan
    data = model_data(table, "me", ["f"])
    assert len(data["made"]) == 238
    assert data["left_out"] == 1
    assert data["x"].shape == (238, 2)


def test_auc_gain_finds_a_real_effect_and_not_a_missing_one():
    strong = model_data(fake_table(effect=2.0), "me", ["f"])
    none = model_data(fake_table(effect=0.0), "me", ["f"])
    assert auc_gain(strong, strong["made"]) > 0.15
    assert abs(auc_gain(none, none["made"])) < 0.1


def test_block_test_p_value():
    data = model_data(fake_table(effect=2.0), "me", ["f"])
    observed, p, null = block_test(lambda made: auc_gain(data, made), data["made"], data["groups"], n=19)
    assert len(null) == 19
    assert p == pytest.approx(0.05)