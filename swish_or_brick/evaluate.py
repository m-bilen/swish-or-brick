import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BLOCK_SIZE = 20
N_SHUFFLES = 10_000
SEED = 0

def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression())

def block_ids(table, size=BLOCK_SIZE):
    block = (table["shot_number"] - 1) // size
    return (table["session_id"] + "/" + table["shooter"] + "/" + block.astype(str)).to_numpy()

def block_groups(ids):
    return [np.flatnonzero(ids == b) for b in pd.unique(ids)]

def shuffle_within(values, groups, rng):
    out = values.copy()
    for idx in groups:
        out[idx] = values[rng.permutation(idx)]
    return out

def session_auc(made, score, sessions):
    total, weight = 0.0, 0
    for session in np.unique(sessions):
        inside = sessions == session
        if len(np.unique(made[inside])) < 2:
            continue
        total += roc_auc_score(made[inside], score[inside]) * inside.sum()
        weight += inside.sum()
    return total / weight

def held_out_scores(x, made, sessions, make_model=logistic):
    scores = np.full(len(made), np.nan)
    for session in np.unique(sessions):
        test = sessions == session
        model = make_model().fit(x[~test], made[~test])
        scores[test] = model.predict_proba(x[test])[:, 1]
    return scores

def model_data(table, shooter, features):
    usable = table[(table["shooter"] == shooter) & table["made"].notna()]
    rows = usable.dropna(subset=features)
    return {
        "x": rows[features + ["shot_number"]].to_numpy(),
        "x_base": rows[["shot_number"]].to_numpy(),
        "made": rows["made"].to_numpy().astype(int),
        "sessions": rows["session_id"].to_numpy(),
        "groups": block_groups(block_ids(rows)),
        "left_out": len(usable) - len(rows),
    }

def auc_gain(data, made):
    mech = session_auc(made, held_out_scores(data["x"], made, data["sessions"]), data["sessions"])
    base = session_auc(made, held_out_scores(data["x_base"], made, data["sessions"]), data["sessions"])
    return mech - base

def block_test(statistic, made, groups, n=N_SHUFFLES, seed=SEED):
    rng = np.random.default_rng(seed)
    observed = statistic(made)
    null = np.array([statistic(shuffle_within(made, groups, rng)) for _ in range(n)])
    p = (1 + (null >= observed).sum()) / (1 + n)
    return observed, p, null