import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BLOCK_SIZE = 20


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