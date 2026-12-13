import numpy as np
import pandas as pd
import pytest

from swish_or_brick.features import FEATURES
from swish_or_brick.reliability import robust_sd, shifted_release, still_check, timing_change, wrist_speeds


def test_robust_sd_ignores_one_outlier():
    assert robust_sd(np.array([1.0, 2.0, 3.0, 4.0, 1000.0])) == pytest.approx(1.4826)


def test_shifted_release_moves_by_whole_frames_per_video():
    shots = pd.DataFrame({"video_file": ["a.mp4", "b.mp4"], "release_ms": [1000.0, 1000.0]})
    moved = shifted_release(shots, {"a.mp4": 60, "b.mp4": 30}, -1)
    assert moved["release_ms"].tolist() == pytest.approx([1000 - 1000 / 60, 1000 - 1000 / 30])


def test_timing_change_averages_both_directions():
    base = pd.DataFrame({"shot_id": ["x"]} | {f: [10.0] for f in FEATURES})
    early = base.assign(elbow=7.0)
    late = base.assign(elbow=15.0)
    assert timing_change(base, early, late).loc["x", "elbow"] == pytest.approx(4.0)


def still_person(n=150, fps=60, wobble=0.0):
    t = np.arange(n) * 1000 / fps
    rng = np.random.default_rng(0)
    pose = {"right_shoulder": (0, 0), "left_shoulder": (5, 0), "right_elbow": (10, 0), "right_wrist": (10, -10),
            "right_index": (10, -12), "right_hip": (0, 100), "right_knee": (0, 150), "right_ankle": (0, 200)}
    data = {"frame": np.arange(n), "t_ms": t}
    for name, (x, y) in pose.items():
        data |= {f"{name}_x": x + wobble * rng.normal(size=n), f"{name}_y": y + wobble * rng.normal(size=n),
                 f"{name}_v": np.full(n, 0.9)}
    return pd.DataFrame(data)


def test_still_check_of_a_perfectly_still_person():
    row = still_check(still_person(), 60)
    assert row["elbow"] == pytest.approx(0.0, abs=1e-9)
    assert row["wrist_speed"] == pytest.approx(0.0, abs=1e-9)
    assert row["shoulder_separation"] == pytest.approx(0.05)


def test_still_check_sees_noise():
    assert still_check(still_person(wobble=1.0), 60)["elbow"] > 0.5


def test_wrist_speed_of_a_steady_drift():
    sig = pd.DataFrame({"t_ms": np.arange(0, 1000, 10.0), "right_wrist_x": np.arange(0, 1000, 10.0) / 10,
                        "right_wrist_y": np.zeros(100)})
    assert wrist_speeds(sig, torso=10.0) == pytest.approx(np.full(90, 10.0))