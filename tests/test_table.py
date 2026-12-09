import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import FEATURES
from swish_or_brick.table import add_shot_number, build_table, labeled, real_shots


def make_shots():
    return pd.DataFrame({
        "shot_id": ["a.mp4:1", "a.mp4:2", "a.mp4:3", "b.mp4:1", "a.mp4:4"],
        "session_id": ["S1", "S1", "S1", "S1", "S1"],
        "shooter": ["dad", "dad", "dad", "dad", "me"],
        "video_file": ["a.mp4", "a.mp4", "a.mp4", "b.mp4", "a.mp4"],
        "start_ms": [3000.0, 1000.0, 2000.0, 500.0, 9000.0],
        "release_ms": [3100.0, 1100.0, 2100.0, 600.0, 9100.0],
    })


def make_labels(labels=("made", "missed", "not_a_shot", "made", "cant_tell")):
    return pd.DataFrame({"shot_id": make_shots()["shot_id"], "label": list(labels)})


def test_labeled_refuses_a_shot_without_label():
    with pytest.raises(ValueError):
        labeled(make_shots(), make_labels().iloc[:4])


def test_real_shots_drop_not_a_shot():
    table = real_shots(labeled(make_shots(), make_labels()))
    assert "a.mp4:3" not in table["shot_id"].tolist()
    assert len(table) == 4


def test_shot_number_by_time_and_the_second_video_continues():
    table = add_shot_number(make_shots())
    numbers = dict(zip(table["shot_id"], table["shot_number"]))
    assert numbers == {"a.mp4:2": 1, "a.mp4:3": 2, "a.mp4:1": 3, "b.mp4:1": 4, "a.mp4:4": 1}


def test_build_table_adds_outcome_and_features():
    features = pd.DataFrame({"shot_id": make_shots()["shot_id"]} | {name: 1.0 for name in FEATURES})
    table = build_table(make_shots(), make_labels(), features)
    made = dict(zip(table["shot_id"], table["made"]))
    assert made["a.mp4:1"] == 1 and made["a.mp4:2"] == 0 and np.isnan(made["a.mp4:4"])
    assert table.columns.tolist()[-7:] == FEATURES