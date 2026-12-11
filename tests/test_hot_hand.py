import numpy as np
import pandas as pd
import pytest

from swish_or_brick.hot_hand import history, ordered, rhythm, streak_difference, streak_test, two_sided_p, waits


def make_table(made, sessions=None, numbers=None, videos=None, shooter="me"):
    n = len(made)
    return pd.DataFrame({
        "session_id": sessions or ["S1"] * n, "shooter": [shooter] * n,
        "shot_number": numbers or list(range(1, n + 1)), "made": made,
        "video_file": videos or ["a.mp4"] * n, "start_ms": [5000.0 * i + 700.0 * (i % 3) for i in range(n)],
    })


def test_history_needs_consecutive_known_shots_in_one_session():
    table = make_table([1.0, 0.0, np.nan, 1.0, 1.0, 0.0], sessions=["S1"] * 5 + ["S2"],
                       numbers=[1, 2, 3, 4, 5, 1])
    current, previous = history(ordered(table), 1)
    t = ordered(table)
    pairs = [(t.loc[p[0], "shot_number"], t.loc[c, "shot_number"], t.loc[c, "session_id"]) for c, p in zip(current, previous)]
    assert pairs == [(1, 2, "S1"), (4, 5, "S1")]


def test_streak_difference_after_two_makes_vs_two_misses():
    made = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0], dtype=float)
    current, previous = history(ordered(make_table(made)), 2)
    assert streak_difference(made, current, previous) == pytest.approx(1 / 3 - 1 / 2)


def test_two_sided_p_uses_the_smaller_tail_twice():
    null = np.arange(100.0)
    assert two_sided_p(95.0, null) == pytest.approx(2 * 6 / 101)
    assert two_sided_p(2.0, null) == pytest.approx(2 * 4 / 101)
    assert two_sided_p(50.0, null) == 1.0


def test_waits_are_missing_across_videos():
    table = make_table([1.0, 0.0, 1.0], videos=["a.mp4", "a.mp4", "b.mp4"])
    t = ordered(table)
    current, previous = history(t, 1)
    wait = waits(t, current, previous)
    assert wait[0] == pytest.approx(5.7) and np.isnan(wait[1])


def streaky(n=400, seed=0):
    rng = np.random.default_rng(seed)
    made = [1.0]
    for _ in range(n - 1):
        made.append(float(rng.random() < (0.8 if made[-1] == 1 else 0.2)))
    return make_table(made)


def test_streak_test_finds_a_strong_hot_hand():
    result = streak_test(streaky(), "me", 1, n_shuffles=19, n_boot=20)
    assert result["difference"] > 0.4
    assert result["p"] == pytest.approx(0.1)


def test_rhythm_reports_three_effects_with_p_values():
    result = rhythm(streaky(), "me", n_shuffles=19, n_boot=20)
    for name in ["wait_after_make_minus_miss_s", "hot_hand_given_wait", "short_wait_after_miss_per_sd"]:
        assert {name, f"{name}_p", f"{name}_low"} <= set(result)