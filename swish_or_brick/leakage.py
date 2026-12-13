import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from swish_or_brick.ball import MIN_CONF
from swish_or_brick.evaluate import SEED, held_out_scores, logistic, model_data, session_auc
from swish_or_brick.features import BASKET_SIDE
from swish_or_brick.features import FEATURES
from swish_or_brick.results import random_forest

FOLDS = 5
MODELS = {"logistic": logistic, "random forest": random_forest}
LAUNCH_POINTS = 3


def random_split_scores(x, made, make_model, folds=FOLDS, seed=SEED):
    scores = np.full(len(made), np.nan)
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(x):
        scores[test] = make_model().fit(x[train], made[train]).predict_proba(x[test])[:, 1]
    return scores

def split_scores(data, x, split, make_model):
    if split == "held-out session":
        return held_out_scores(x, data["made"], data["sessions"], make_model=make_model)
    return random_split_scores(x, data["made"], make_model)

def m1(table, shooter, features=FEATURES):
    data = model_data(table, shooter, features)
    rows = []
    for model_name, make_model in MODELS.items():
        for split in ["held-out session", "random 5-fold"]:
            mech = roc_auc_score(data["made"], split_scores(data, data["x"], split, make_model))
            base = roc_auc_score(data["made"], split_scores(data, data["x_base"], split, make_model))
            rows.append({"shooter": shooter, "model": model_name, "split": split,
                         "pooled_auc_mechanics": mech, "pooled_auc_baseline": base, "gain": mech - base})
    return pd.DataFrame(rows)


def launch_angle(ball, release_ms, points=LAUNCH_POINTS, min_conf=MIN_CONF, basket_side=BASKET_SIDE):
    after = ball[(ball["conf"] >= min_conf) & (ball["t_ms"] > release_ms)].sort_values("t_ms").head(points)
    if len(after) < points:
        return np.nan
    dx = (after["ball_x"].iloc[-1] - after["ball_x"].iloc[0]) * basket_side
    dy = after["ball_y"].iloc[0] - after["ball_y"].iloc[-1]
    return float(np.degrees(np.arctan2(dy, dx)))

def launch_angles(table, balls):
    angles = []
    for row in table.itertuples():
        ball = balls[row.video_file]
        start_frame = int(row.shot_id.split(":")[1])
        angles.append(launch_angle(ball[ball["start_frame"] == start_frame], row.release_ms))
    return pd.Series(angles, index=table.index)

def m2(table, angles, shooter, features=FEATURES):
    rows = []
    for name, used in [("main", features), ("with launch angle", features + ["launch_angle"])]:
        data = model_data(table.assign(launch_angle=angles), shooter, used)
        made, sessions = data["made"], data["sessions"]
        mech = held_out_scores(data["x"], made, sessions)
        base = held_out_scores(data["x_base"], made, sessions)
        rows.append({"shooter": shooter, "features": name, "shots": len(made),
                     "auc_mechanics": session_auc(made, mech, sessions), "auc_baseline": session_auc(made, base, sessions),
                     "gain": session_auc(made, mech, sessions) - session_auc(made, base, sessions),
                     "pooled_auc_mechanics": roc_auc_score(made, mech)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from swish_or_brick.ball_all import part_path
    from swish_or_brick.config import DATA_DIR, TABLE_PATH

    table = pd.read_csv(TABLE_PATH)
    balls = {v: pd.read_parquet(part_path(v)) for v in table["video_file"].unique()}
    angles = launch_angles(table, balls)
    print(f"M2 condition: {angles.notna().mean():.1%} of shots have 3 ball positions after release "
          f"(needs 80%); median launch angle {angles.median():.1f} degrees")
    shooters = ["mehmet", "father"]
    random_split = pd.concat([m1(table, s) for s in shooters])
    random_split.to_csv(DATA_DIR / "results_m1.csv", index=False)
    print(random_split.round(4).to_string(index=False))
    if angles.notna().mean() >= 0.8:
        after_release = pd.concat([m2(table, angles, s) for s in shooters])
        after_release.to_csv(DATA_DIR / "results_m2.csv", index=False)
        print(after_release.round(4).to_string(index=False))