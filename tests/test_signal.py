import numpy as np
import pytest
import pandas as pd 

from swish_or_brick.signals import even_grid, smooth, to_grid, shot_frames, shot_signals, visible_xy


def test_even_grid_steps_at_frame_rate():
    grid = even_grid(np.array([0.0, 50.0, 100.0]), 60)
    assert len(grid) == 7
    assert grid[1] == pytest.approx(16.667, abs=1e-3)


def test_to_grid_interpolates_between_frames():
    t = np.array([0.0, 20.0, 40.0])
    v = np.array([0.0, 2.0, 4.0])
    assert to_grid(t, v, np.array([10.0, 30.0])).tolist() == pytest.approx([1.0, 3.0])


def test_to_grid_leaves_long_gaps_empty():
    t = np.array([0.0, 20.0, 200.0, 220.0])
    v = np.array([0.0, 2.0, 20.0, 22.0])
    out = to_grid(t, v, np.array([10.0, 100.0, 210.0]))
    assert out[0] == pytest.approx(1.0)
    assert np.isnan(out[1])
    assert out[2] == pytest.approx(21.0)


def test_missing_landmark_counts_as_gap():
    t = np.arange(0, 200, 20.0)
    v = t / 10
    v[3:9] = np.nan
    out = to_grid(t, v, np.array([30.0, 110.0]))
    assert out[0] == pytest.approx(3.0)
    assert np.isnan(out[1])


def test_to_grid_does_not_extend_past_the_recording():
    out = to_grid(np.array([0.0, 20.0]), np.array([0.0, 2.0]), np.array([-5.0, 25.0]))
    assert np.isnan(out).all()


def test_smooth_keeps_a_parabola():
    x = np.arange(20.0)
    y = 0.5 * x**2 - 3 * x + 1
    assert smooth(y, 60).tolist() == pytest.approx(y.tolist())


def test_smooth_leaves_short_runs_missing():
    y = np.arange(20.0)
    y[5] = np.nan
    out = smooth(y, 60)
    assert np.isnan(out[:6]).all()
    assert np.isfinite(out[6:]).all()


def test_smooth_reduces_noise():
    y = np.random.default_rng(0).normal(size=200)
    assert smooth(y, 60).std() < y.std()

def test_even_grid_stays_inside_the_recording():
    t = np.array([0.0, 40.0, 95.0])
    grid = even_grid(t, 60)
    assert grid[-1] <= t[-1]
    assert np.isfinite(to_grid(t, t, grid)).all()

def make_frames(n=120, fps=60):
    t = np.arange(n) * 1000 / fps
    data = {"frame": np.arange(n), "t_ms": t}
    for name in ["right_wrist", "right_knee"]:
        data[f"{name}_x"] = t / 10
        data[f"{name}_y"] = np.full(n, 5.0)
        data[f"{name}_v"] = np.full(n, 0.9)
    return pd.DataFrame(data)


def test_low_visibility_is_missing():
    df = make_frames()
    df.loc[3, "right_wrist_v"] = 0.4
    x, y = visible_xy(df, "right_wrist")
    assert np.isnan(x[3]) and np.isnan(y[3])
    assert np.isfinite(x[2])


def test_shot_frames_cover_knee_window_and_padding():
    frames = shot_frames(make_frames(200), start_ms=1500, release_ms=2000)
    assert frames["t_ms"].min() >= 300
    assert frames["t_ms"].max() <= 2200


def test_shot_signals_keep_a_straight_motion():
    signals = shot_signals(make_frames(), 60, ["right_wrist", "right_knee"])
    assert list(signals.columns) == ["t_ms", "right_wrist_x", "right_wrist_y", "right_knee_x", "right_knee_y"]
    assert signals["right_wrist_x"].to_numpy() == pytest.approx(signals["t_ms"].to_numpy() / 10)