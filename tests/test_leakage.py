import numpy as np
import pandas as pd
import pytest

from swish_or_brick.evaluate import logistic
from swish_or_brick.features import FEATURES
from swish_or_brick.leakage import launch_angle, m1, random_split_scores


def test_random_split_scores_every_shot_once_from_a_model_that_did_not_see_it():
    seen = []

    class Spy:
        def fit(self, x, y):
            seen.append(set(x[:, 0]))
            return self

        def predict_proba(self, x):
            return np.column_stack([np.zeros(len(x)), np.full(len(x), 0.5)])

    x = np.arange(20.0).reshape(-1, 1)
    scores = random_split_scores(x, np.arange(20) % 2, Spy)
    assert np.isfinite(scores).all()
    assert len(seen) == 5 and all(len(s) == 16 for s in seen)


def session_table(seed=0, n_sessions=6, per_session=80):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        level, shift = rng.uniform(0.2, 0.8), rng.normal(0, 3)
        for k in range(per_session):
            rows.append({"session_id": f"S{s}", "shooter": "me", "shot_number": k + 1,
                         "made": float(rng.random() < level)} | {f: shift + rng.normal() for f in FEATURES})
    return pd.DataFrame(rows)


def test_random_split_finds_the_session_through_its_camera_shift():
    result = m1(session_table(), "me").set_index(["model", "split"])
    honest = result.loc[("random forest", "held-out session"), "pooled_auc_mechanics"]
    leaky = result.loc[("random forest", "random 5-fold"), "pooled_auc_mechanics"]
    assert leaky > honest + 0.1


def test_launch_angle_from_the_first_three_confident_positions_after_release():
    ball = pd.DataFrame({"t_ms": [90.0, 110.0, 120.0, 130.0, 140.0, 150.0],
                         "ball_x": [0.0, 0.0, 99.0, 10.0, 20.0, 30.0],
                         "ball_y": [500.0, 100.0, 0.0, 90.0, 80.0, 70.0],
                         "conf": [0.9, 0.9, 0.1, 0.9, 0.9, 0.9]})
    assert launch_angle(ball, release_ms=100.0) == pytest.approx(45.0)
    assert np.isnan(launch_angle(ball, release_ms=135.0))