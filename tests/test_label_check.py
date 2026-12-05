import pandas as pd

from swish_or_brick.label_check import sample_check_a, sample_check_b


def make_shots():
    rows = [{"shot_id": f"{s}{p}:{i}", "session_id": s, "shooter": p}
            for s in ["S1", "S2"] for p in ["a", "b"] for i in range(100)]
    return pd.DataFrame(rows)


def test_check_a_takes_ten_percent_per_group_and_skips_used():
    shots = make_shots()
    used = {f"S1a:{i}" for i in range(50)}
    sample = sample_check_a(shots, used)
    assert sample.groupby(["session_id", "shooter"]).size().tolist() == [10, 10, 10, 10]
    assert not sample["shot_id"].isin(used).any()


def test_check_b_is_disjoint_from_used():
    shots = make_shots()
    a = sample_check_a(shots, set())
    b = sample_check_b(shots, set(a["shot_id"]), per_shooter=20)
    assert b["shooter"].value_counts().tolist() == [20, 20]
    assert not b["shot_id"].isin(a["shot_id"]).any()


def test_samples_are_repeatable():
    shots = make_shots()
    assert sample_check_a(shots, set())["shot_id"].tolist() == sample_check_a(shots, set())["shot_id"].tolist()