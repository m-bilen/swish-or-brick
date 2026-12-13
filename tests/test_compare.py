import numpy as np
import pandas as pd
import pytest

from swish_or_brick.compare import session_differences, shooter_difference
from swish_or_brick.features import FEATURES


def make_table():
    rows = []
    for s, camera in [("S1", 0.0), ("S2", 10.0), ("S3", -5.0)]:
        for shooter, own in [("mehmet", 0.0), ("father", 3.0)]:
            for k in range(5):
                rows.append({"session_id": s, "shooter": shooter} | {f: camera + own + k for f in FEATURES})
    return pd.DataFrame(rows)


def test_camera_shift_cancels_inside_each_session():
    assert session_differences(make_table())["elbow"].tolist() == pytest.approx([3.0, 3.0, 3.0])


def test_shooter_difference_is_father_minus_mehmet_with_an_interval():
    result = shooter_difference(make_table(), n_boot=50).set_index("feature")
    assert result.loc["elbow", "father_minus_mehmet"] == pytest.approx(3.0)
    assert result.loc["elbow", "low"] == pytest.approx(3.0) and result.loc["elbow", "high"] == pytest.approx(3.0)
    assert result.loc["elbow", "sessions"] == 3