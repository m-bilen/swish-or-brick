import numpy as np
import pandas as pd
import pytest

from swish_or_brick.evaluate import block_groups, block_ids, session_auc, shuffle_within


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