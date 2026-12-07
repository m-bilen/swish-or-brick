import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import (at_release, ball_y_at, has_gap, joint_angles, knee_bend, lean, release_height,
                                     torso_length, value_at, wrist_speed)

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

def test_torso_length_is_the_median_of_visible_frames():
    frames = pd.DataFrame({
        "right_shoulder_x": [0.0, 0.0, 0.0, 0.0], "right_shoulder_y": [0.0, 0.0, 0.0, 0.0],
        "right_shoulder_v": [0.9, 0.9, 0.9, 0.9],
        "right_hip_x": [0.0, 0.0, 0.0, 0.0], "right_hip_y": [100.0, 102.0, 98.0, 500.0],
        "right_hip_v": [0.9, 0.9, 0.9, 0.1],
    })
    assert torso_length(frames) == pytest.approx(100.0)


def test_has_gap_looks_only_inside_the_window():
    t = np.array([0.0, 10.0, 20.0, 30.0])
    v = np.array([np.nan, 1.0, 2.0, 3.0])
    assert not has_gap(t, v, 10.0, 30.0)
    assert has_gap(t, v, 0.0, 30.0)


def wrist_moving(speed_px_per_s, n=40):
    t = np.arange(n) * 10.0
    return pd.DataFrame({"t_ms": t, "right_wrist_x": speed_px_per_s * 0.6 * t / 1000,
                         "right_wrist_y": -speed_px_per_s * 0.8 * t / 1000})


def test_wrist_speed_in_torso_lengths_per_second():
    sig = wrist_moving(500.0)
    assert wrist_speed(sig, release_ms=305.0, torso=100.0) == pytest.approx(5.0)


def test_wrist_speed_is_missing_with_a_gap_in_the_last_100_ms():
    sig = wrist_moving(500.0)
    sig.loc[25, "right_wrist_x"] = np.nan
    assert np.isnan(wrist_speed(sig, release_ms=305.0, torso=100.0))

def test_ball_y_at_interpolates_between_the_frames_around_release():
    t = np.array([0.0, 16.7, 33.3])
    y = np.array([300.0, 280.0, 260.0])
    assert ball_y_at(t, y, 25.0, 16.7) == pytest.approx(270.0, abs=0.1)


def test_ball_y_at_uses_the_one_side_found():
    t = np.array([0.0, 16.7])
    y = np.array([300.0, 280.0])
    assert ball_y_at(t, y, 25.0, 16.7) == pytest.approx(280.0)


def test_ball_y_at_is_missing_without_a_ball_within_one_frame():
    t = np.array([0.0, 60.0])
    y = np.array([300.0, 260.0])
    assert np.isnan(ball_y_at(t, y, 25.0, 16.7))


def test_release_height_in_torso_lengths_above_the_ankle():
    sig = pd.DataFrame({"t_ms": [0.0, 20.0, 40.0], "right_ankle_y": [400.0, 400.0, 400.0]})
    ball = pd.DataFrame({"t_ms": [0.0, 16.7, 33.3], "ball_y": [200.0, 200.0, 50.0], "conf": [0.8, 0.8, 0.1]})
    assert release_height(sig, ball, 20.0, 60, torso=100.0) == pytest.approx(2.0)