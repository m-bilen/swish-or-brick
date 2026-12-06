import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import joint_angles, lean, value_at


def test_value_at_interpolates_between_grid_points():
    assert value_at(np.array([0.0, 10.0]), np.array([100.0, 120.0]), 2.5) == pytest.approx(105.0)


def test_value_at_is_missing_next_to_a_gap_or_outside():
    t = np.array([0.0, 10.0, 20.0])
    v = np.array([1.0, np.nan, 3.0])
    assert np.isnan(value_at(t, v, 5.0))
    assert np.isnan(value_at(t, v, 25.0))


def test_lean_is_zero_upright_and_positive_toward_basket():
    hip = np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]])
    shoulder = np.array([[0.0, 0.0], [10.0, 0.0], [-10.0, 0.0]])
    assert lean(shoulder, hip).tolist() == pytest.approx([0.0, 45.0, -45.0])


def test_joint_angles_of_a_known_pose():
    point = {
        "right_shoulder": (0.0, 0.0), "right_elbow": (10.0, 0.0), "right_wrist": (10.0, -10.0),
        "right_hip": (0.0, 20.0), "right_knee": (0.0, 30.0), "right_ankle": (0.0, 40.0),
    }
    sig = pd.DataFrame({"t_ms": [0.0]} | {f"{n}_{a}": [p[i]] for n, p in point.items() for i, a in enumerate("xy")})
    row = joint_angles(sig).iloc[0]
    assert row["elbow"] == pytest.approx(90.0)
    assert row["upper_arm"] == pytest.approx(90.0)
    assert row["knee"] == pytest.approx(180.0)
    assert row["trunk_lean"] == pytest.approx(0.0)