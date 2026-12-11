import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score

from swish_or_brick.best_range import (holm, in_chosen_bin, range_data, range_gain, range_on_all_sessions,
                                       session_centered, sessions_better)
from swish_or_brick.evaluate import N_SHUFFLES, SEED, auc_gain, block_test, held_out_scores, model_data, session_auc
from swish_or_brick.features import FEATURES

N_BOOT = 2000
SESSIONS_30_FPS = {"S05", "S06"}
NO_KNEE = [name for name in FEATURES if name not in ("knee_bend", "knee_to_release_ms")]


def random_forest():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=20, random_state=SEED)

def gain_from_scores(made, mech, base, sessions):
    return session_auc(made, mech, sessions) - session_auc(made, base, sessions)

def bootstrap_samples(groups, sessions, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    by_session = {}
    for idx in groups:
        by_session.setdefault(sessions[idx[0]], []).append(idx)
    for _ in range(n):
        yield np.concatenate([blocks[i] for blocks in by_session.values()
                              for i in rng.integers(0, len(blocks), len(blocks))])

def interval(statistic, groups, sessions, n=N_BOOT, seed=SEED):
    values = [statistic(idx) for idx in bootstrap_samples(groups, sessions, n, seed)]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)

def a1a(table, shooter, features=FEATURES, n_shuffles=N_SHUFFLES, n_boot=N_BOOT):
    data = model_data(table, shooter, features)
    made, sessions = data["made"], data["sessions"]
    mech = held_out_scores(data["x"], made, sessions)
    base = held_out_scores(data["x_base"], made, sessions)
    forest = held_out_scores(data["x"], made, sessions, make_model=random_forest)
    _, p, _ = block_test(lambda m: auc_gain(data, m), made, data["groups"], n=n_shuffles)
    low, high = interval(lambda i: gain_from_scores(made[i], mech[i], base[i], sessions[i]),
                         data["groups"], sessions, n_boot)
    fps30 = np.isin(sessions, list(SESSIONS_30_FPS))
    return {
        "shooter": shooter, "features": len(features), "shots": len(made), "left_out": data["left_out"],
        "auc_mechanics": session_auc(made, mech, sessions), "auc_baseline": session_auc(made, base, sessions),
        "gain": gain_from_scores(made, mech, base, sessions), "low": low, "high": high, "p": p,
        "gain_30fps": gain_from_scores(made[fps30], mech[fps30], base[fps30], sessions[fps30]),
        "gain_60fps": gain_from_scores(made[~fps30], mech[~fps30], base[~fps30], sessions[~fps30]),
        "auc_forest": session_auc(made, forest, sessions),
        "pooled_auc_mechanics": roc_auc_score(made, mech), "pooled_auc_baseline": roc_auc_score(made, base),
        "log_loss_mechanics": log_loss(made, mech), "log_loss_baseline": log_loss(made, base),
    }

def a1b_feature(table, shooter, feature, n_shuffles=N_SHUFFLES, n_boot=N_BOOT):
    data = range_data(table, shooter, feature)
    made = data["made"]
    inside = in_chosen_bin(data, made)
    gain, p, _ = block_test(lambda m: range_gain(data, m), made, data["groups"], n=n_shuffles)
    low, high = interval(lambda i: made[i][inside[i]].mean() - made[i][~inside[i]].mean(),
                         data["groups"], data["sessions"], n_boot)
    lower, upper = range_on_all_sessions(data, made)
    return {"shooter": shooter, "feature": feature, "shots": len(made), "gain": gain, "low": low, "high": high,
            "p": p, "sessions_better": sessions_better(data, made), "range_low": lower, "range_high": upper}

def a1b(table, centered, shooter, n_shuffles=N_SHUFFLES, n_boot=N_BOOT):
    raw = pd.DataFrame([a1b_feature(table, shooter, f, n_shuffles, n_boot) for f in FEATURES])
    cen = pd.DataFrame([a1b_feature(centered, shooter, f, n_shuffles, n_boot) for f in FEATURES])
    raw["holm"] = holm(raw["p"])
    raw["p_centered"] = cen["p"].to_numpy()
    raw["gain_centered"] = cen["gain"].to_numpy()
    raw["holds"] = raw["holm"] & (raw["p_centered"] < 0.05)
    return raw


if __name__ == "__main__":
    import sys
    import time

    from swish_or_brick.config import DATA_DIR, TABLE_PATH

    trial = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sizes = {"n_shuffles": trial, "n_boot": trial} if trial else {}
    table = pd.read_csv(TABLE_PATH)
    centered = session_centered(table, FEATURES)
    runs = [("mehmet", "raw", table, FEATURES), ("mehmet", "centered", centered, FEATURES),
            ("father", "raw", table, FEATURES), ("father", "centered", centered, FEATURES),
            ("father", "raw", table, NO_KNEE)]
    together = []
    for shooter, values, source, features in runs:
        start = time.time()
        together.append({"values": values} | a1a(source, shooter, features, **sizes))
        print(f"A1a {shooter}, {values}, {len(features)} features: {time.time() - start:.0f} s")
    start = time.time()
    ranges = pd.concat([a1b(table, centered, shooter, **sizes) for shooter in ["mehmet", "father"]])
    print(f"A1b both shooters: {time.time() - start:.0f} s")
    if not trial:
        together = pd.DataFrame(together)
        together.to_csv(DATA_DIR / "results_a1a.csv", index=False)
        ranges.to_csv(DATA_DIR / "results_a1b.csv", index=False)
        print(together.round(4).to_string(index=False))
        print(ranges.round(4).to_string(index=False))