import numpy as np
import pytest

from swish_or_brick.signals import even_grid, smooth, to_grid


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