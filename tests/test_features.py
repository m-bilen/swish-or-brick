import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import (FEATURES, all_features, missing_counts, at_release, ball_y_at, has_gap, joint_angles, knee_bend, landmark_columns, lean,
                                     release_height, shot_features, torso_length, torso_lengths, value_at, wrist_speed)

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

POSE = {
    "right_shoulder": (0.0, 0.0), "right_elbow": (10.0, 0.0), "right_wrist": (10.0, -10.0),
    "right_index": (10.0, -12.0), "right_hip": (0.0, 100.0), "right_knee": (0.0, 150.0), "right_ankle": (0.0, 200.0),
}


def still_pose(n=200, fps=60):
    t = np.arange(n) * 1000 / fps
    data = {"frame": np.arange(n), "t_ms": t}
    for name, (x, y) in POSE.items():
        data |= {f"{name}_x": np.full(n, x), f"{name}_y": np.full(n, y), f"{name}_v": np.full(n, 0.9)}
    return pd.DataFrame(data)


def test_torso_lengths_join_both_parts_of_a_session():
    a, b = still_pose(), still_pose()
    a.loc[a["frame"] >= 100, "right_hip_y"] = 200.0
    b["right_hip_y"] = 300.0
    sessions = pd.DataFrame({"session_id": ["S1", "S1", "S1"], "shooter": ["me", "dad", "dad"],
                             "video_file": ["a.mp4", "a.mp4", "b.mp4"],
                             "start_frame": [0, 100, 0], "end_frame": [100, 200, 100]})
    torsos = torso_lengths(sessions, {"a.mp4": a, "b.mp4": b})
    assert torsos[("S1", "me")] == pytest.approx(100.0)
    assert torsos[("S1", "dad")] == pytest.approx(250.0)


def test_shot_features_of_a_still_pose():
    landmarks = still_pose()
    ball = pd.DataFrame({"t_ms": [2500.0, 2516.7], "ball_y": [-50.0, -50.0], "conf": [0.9, 0.9]})
    values = shot_features(landmarks[landmark_columns()], ball, start_ms=2400.0, release_ms=2510.0, fps=60, torso=100.0)
    assert list(values) == ["elbow", "upper_arm", "knee_bend", "trunk_lean", "release_height", "wrist_speed",
                            "knee_to_release_ms"]
    assert values["elbow"] == pytest.approx(90.0)
    assert values["upper_arm"] == pytest.approx(90.0)
    assert values["knee_bend"] == pytest.approx(180.0)
    assert values["trunk_lean"] == pytest.approx(0.0)
    assert values["release_height"] == pytest.approx(2.5)
    assert values["wrist_speed"] == pytest.approx(0.0)


def test_all_features_uses_only_the_ball_of_that_shot():
    shots = pd.DataFrame({"shot_id": ["a.mp4:1"], "video_file": ["a.mp4"], "start_frame": [1], "session_id": ["S1"],
                          "shooter": ["me"], "start_ms": [2400.0], "release_ms": [2510.0]})
    ball = pd.DataFrame({"start_frame": [1, 1, 9], "t_ms": [2500.0, 2516.7, 2505.0],
                         "ball_y": [-50.0, -50.0, -900.0], "conf": [0.9, 0.9, 0.9]})
    features = all_features(shots, {"a.mp4": still_pose()[landmark_columns()]}, {"a.mp4": ball},
                            {"a.mp4": 60}, {("S1", "me"): 100.0})
    assert features.columns.tolist() == ["shot_id"] + FEATURES
    assert features["release_height"].iloc[0] == pytest.approx(2.5)


def test_missing_counts_per_session_and_shooter():
    features = pd.DataFrame({"shot_id": ["x", "y", "z"]} | {name: [1.0, np.nan, np.nan] for name in FEATURES})
    shots = pd.DataFrame({"shot_id": ["x", "y", "z"], "session_id": ["S1", "S1", "S2"], "shooter": ["me", "me", "me"]})
    counts = missing_counts(features, shots)
    assert counts.loc[("S1", "me"), "elbow"] == 1
    assert counts.loc[("S2", "me"), "knee_bend"] == 1