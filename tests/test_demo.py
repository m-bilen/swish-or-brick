import numpy as np
import pandas as pd

from swish_or_brick.demo import (POSE_NAMES, ball_after_release, crop_box, matching_frame, median_pose, nearest_row,
                                 normalized, pick_demo_shots, pose_points, shared_palette, tags,
                                 timeline)


def test_nearest_row_picks_closest_time():
    landmarks = pd.DataFrame({"frame": [10, 11, 12], "t_ms": [100.0, 116.7, 133.3]})
    assert nearest_row(landmarks, 120)["frame"] == 11


def test_ball_after_release_counts_confident_detections_inside_window():
    table = pd.DataFrame({"shot_id": ["v:5", "v:9"], "video_file": ["v", "v"], "start_frame": [5, 9],
                          "release_ms": [1000.0, 5000.0]})
    balls = pd.DataFrame({"video_file": ["v"] * 5, "start_frame": [5, 5, 5, 5, 9],
                          "t_ms": [900.0, 1100.0, 1200.0, 1700.0, 5100.0],
                          "conf": [0.9, 0.9, 0.1, 0.9, np.nan]})
    counts = ball_after_release(balls, table, after_ms=600)
    assert counts.to_dict() == {"v:5": 1, "v:9": 0}


def test_pick_demo_shots_takes_one_made_60fps_shot_each_from_the_best_shared_session():
    table = pd.DataFrame({
        "shot_id": ["a", "b", "c", "d", "e", "f"],
        "session_id": ["S1", "S1", "S2", "S2", "S3", "S3"],
        "shooter": ["mehmet", "father"] * 3,
        "made": [1, 1, 1, 1, 1, 0],
    })
    fps = pd.Series({"S1": 60, "S2": 60, "S3": 60})
    counts = pd.Series({"a": 5, "b": 2, "c": 4, "d": 4, "e": 30, "f": 30})
    shots = pick_demo_shots(table, fps, counts)
    assert shots["shot_id"].tolist() == ["c", "d"]
    assert shots["shooter"].tolist() == ["mehmet", "father"]


def test_pick_demo_shots_skips_30fps_sessions():
    table = pd.DataFrame({"shot_id": ["a", "b", "c", "d"], "session_id": ["S1", "S1", "S2", "S2"],
                          "shooter": ["mehmet", "father"] * 2, "made": [1, 1, 1, 1]})
    shots = pick_demo_shots(table, pd.Series({"S1": 30, "S2": 60}), pd.Series({"a": 9, "b": 9, "c": 1, "d": 1}))
    assert set(shots["session_id"]) == {"S2"}


def test_crop_box_keeps_roi_and_ball_inside_with_panel_aspect():
    roi = (100, 400, 300, 300)
    ball = np.array([[500.0, 150.0]])
    x0, y0, x1, y1 = crop_box(roi, ball, (1080, 1920), aspect=2 / 3)
    assert x0 <= 100 and x1 >= 500 and y0 <= 150 and y1 >= 700
    assert abs((x1 - x0) / (y1 - y0) - 2 / 3) < 0.01
    assert x0 >= 0 and y0 >= 0 and x1 <= 1080 and y1 <= 1920


def test_crop_box_stays_inside_a_small_frame():
    x0, y0, x1, y1 = crop_box((0, 0, 500, 500), np.empty((0, 2)), (400, 400), aspect=2 / 3)
    assert x0 >= 0 and y0 >= 0 and x1 <= 400 and y1 <= 400
    assert abs((x1 - x0) / (y1 - y0) - 2 / 3) < 0.01


def test_tags_show_release_for_a_short_time_only():
    assert tags(990, 1000, show_ms=200) == []
    assert tags(1050, 1000, show_ms=200) == ["release"]
    assert tags(1300, 1000, show_ms=200) == []


def test_shared_palette_has_at_most_the_asked_colours():
    frames = [np.full((4, 4, 3), v, dtype=np.uint8) for v in range(0, 250, 10)]
    palette = shared_palette(frames, colours=8, samples=5)
    assert len(palette.getcolors()) <= 8


def test_timeline_holds_release_and_end():
    steps = timeline(before_ms=100, after_ms=100, fps=10, release_hold=3, end_hold=2)
    assert [dt for dt, _ in steps] == [-100, 0, 0, 0, 0, 100, 100, 100]
    assert [phase for _, phase in steps] == [None, None, "release", "release", "release", None, "end", "end"]


def test_timeline_also_holds_at_the_knee_when_given():
    steps = timeline(knee_dt=-90, before_ms=100, after_ms=100, fps=10, knee_hold=2, release_hold=1, end_hold=1)
    assert [dt for dt, _ in steps] == [-100, -100, -100, 0, 0, 100, 100]
    assert [phase for _, phase in steps] == [None, "knee", "knee", None, "release", None, "end"]


def row_from(points, visible=1.0):
    row = {}
    for name, (x, y) in zip(POSE_NAMES, points):
        row.update({f"{name}_x": x, f"{name}_y": y, f"{name}_v": visible})
    return pd.Series(row)


def test_pose_points_hides_low_visibility_landmarks():
    row = row_from([(i, i) for i in range(len(POSE_NAMES))])
    row["nose_v"] = 0.1
    points = pose_points(row)
    assert np.isnan(points[0]).all() and np.isfinite(points[1:]).all()


def test_normalized_puts_hip_at_origin_torso_length_one_and_y_up():
    points = np.zeros((len(POSE_NAMES), 2))
    points[POSE_NAMES.index("right_hip")] = (200, 500)
    points[POSE_NAMES.index("right_shoulder")] = (200, 300)
    points[POSE_NAMES.index("right_knee")] = (250, 600)
    out = normalized(points)
    assert np.allclose(out[POSE_NAMES.index("right_hip")], (0, 0))
    assert np.allclose(out[POSE_NAMES.index("right_shoulder")], (0, 1))
    assert np.allclose(out[POSE_NAMES.index("right_knee")], (0.25, -0.5))


def test_median_pose_ignores_missing_points():
    a = np.array([[1.0, 1.0], [np.nan, np.nan]])
    b = np.array([[3.0, 3.0], [2.0, 2.0]])
    assert np.allclose(median_pose([a, b]), [[2, 2], [2, 2]])


def test_matching_frame_uses_timestamps_not_positions():
    times = np.array([1000.0, 1016.7, 1033.3])
    frames = np.array([60, 61, 62])
    assert matching_frame(1016.7, times, frames) == 61
    assert matching_frame(1025.0, times, frames) is None