import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import at_release, joint_angles, knee_bend, lean, value_at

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

def test_at_release_interpolates_each_angle():
    angles = pd.DataFrame({"t_ms": [0.0, 20.0], "elbow": [100.0, 140.0], "upper_arm": [90.0, 110.0], "trunk_lean": [0.0, 4.0]})
    assert at_release(angles, 10.0) == pytest.approx({"elbow": 120.0, "upper_arm": 100.0, "trunk_lean": 2.0})


T = np.arange(0.0, 2000.0, 20.0)
START, RELEASE = 1200.0, 1500.0


def knee_with_dips(dips):
    knee = np.full(len(T), 170.0)
    for t, depth in dips.items():
        i = int(t / 20)
        knee[i - 1], knee[i], knee[i + 1] = depth + 20, depth, depth + 20
    return knee


def test_knee_bend_takes_the_last_deep_minimum():
    knee = knee_with_dips({600: 120.0, 1300: 130.0})
    assert knee_bend(T, knee, START, RELEASE) == pytest.approx((130.0, 200.0))


def test_knee_bend_skips_a_shallow_minimum():
    knee = knee_with_dips({600: 120.0})
    knee[64:67] = [169.0, 168.0, 169.0]
    assert knee_bend(T, knee, START, RELEASE) == pytest.approx((120.0, 900.0))


def test_knee_bend_falls_back_to_the_smallest_angle():
    knee = 120.0 + T / 40
    assert knee_bend(T, knee, START, RELEASE) == pytest.approx((125.0, 1300.0))


def test_knee_bend_is_missing_with_a_gap_in_the_window_only():
    knee = knee_with_dips({600: 120.0})
    knee[5] = np.nan
    assert knee_bend(T, knee, START, RELEASE) == pytest.approx((120.0, 900.0))
    knee[50] = np.nan
    assert np.isnan(knee_bend(T, knee, START, RELEASE)).all()