import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from swish_or_brick.evaluate import N_SHUFFLES, SEED, block_groups, block_ids, shuffle_within
from swish_or_brick.results import N_BOOT, bootstrap_samples


def ordered(table):
    return table.sort_values(["session_id", "shooter", "shot_number"]).reset_index(drop=True)

def history(t, k):
    known = t["made"].notna().to_numpy()
    key = (t["session_id"] + "/" + t["shooter"]).to_numpy()
    number = t["shot_number"].to_numpy()
    steps = np.arange(k, 0, -1)
    current, previous = [], []
    for i in range(k, len(t)):
        idx = np.arange(i - k, i)
        if known[i] and known[idx].all() and (key[idx] == key[i]).all() and (number[i] - number[idx] == steps).all():
            current.append(i)
            previous.append(idx)
    return np.array(current, dtype=int), np.array(previous, dtype=int).reshape(-1, k)

def streak_difference(made, current, previous):
    hist = made[previous]
    after_makes, after_misses = (hist == 1).all(axis=1), (hist == 0).all(axis=1)
    return float(made[current][after_makes].mean() - made[current][after_misses].mean())

def two_sided_p(observed, null):
    above = (1 + (null >= observed).sum()) / (1 + len(null))
    below = (1 + (null <= observed).sum()) / (1 + len(null))
    return float(min(1.0, 2 * min(above, below)))

def shuffle_null(statistic, made, groups, n=N_SHUFFLES, seed=SEED):
    rng = np.random.default_rng(seed)
    return np.array([statistic(shuffle_within(made, groups, rng)) for _ in range(n)])

def pair_interval(statistic, t, current, n=N_BOOT, seed=SEED):
    rows = t.iloc[current]
    key = (rows["session_id"] + "/" + rows["shooter"]).to_numpy()
    values = [statistic(idx) for idx in bootstrap_samples(block_groups(block_ids(rows)), key, n, seed)]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)

def streak_test(table, shooter, k, n_shuffles=N_SHUFFLES, n_boot=N_BOOT):
    t = ordered(table[table["shooter"] == shooter])
    made = t["made"].to_numpy(dtype=float)
    current, previous = history(t, k)
    groups = block_groups(block_ids(t))
    observed = streak_difference(made, current, previous)
    null = shuffle_null(lambda m: streak_difference(m, current, previous), made, groups, n_shuffles)
    low, high = pair_interval(lambda i: streak_difference(made, current[i], previous[i]), t, current, n_boot)
    hist = made[previous]
    return {"shooter": shooter, "streak": k, "after_makes": int((hist == 1).all(axis=1).sum()),
            "after_misses": int((hist == 0).all(axis=1).sum()), "difference": observed, "low": low, "high": high,
            "shuffle_mean": float(null.mean()), "p": two_sided_p(observed, null)}

def waits(t, current, previous):
    same_video = t["video_file"].to_numpy()[current] == t["video_file"].to_numpy()[previous[:, -1]]
    seconds = (t["start_ms"].to_numpy()[current] - t["start_ms"].to_numpy()[previous[:, -1]]) / 1000
    return np.where(same_video, seconds, np.nan)

def wait_difference(made, current, previous, wait):
    prev, ok = made[previous[:, -1]], ~np.isnan(wait)
    return float(wait[ok & (prev == 1)].mean() - wait[ok & (prev == 0)].mean())

def marginal_effect(x, y):
    model = LogisticRegression(C=np.inf, max_iter=1000).fit(x, y)
    p = model.predict_proba(x)[:, 1]
    return float(model.coef_[0, 0] * np.mean(p * (1 - p)))

def rhythm_statistics(made, current, previous, wait, z):
    prev, now = made[previous[:, 0]], made[current].astype(int)
    misses = prev == 0
    return {
        "wait_after_make_minus_miss_s": wait_difference(made, current, previous, wait),
        "hot_hand_given_wait": marginal_effect(np.column_stack([prev, z]), now),
        "short_wait_after_miss_per_sd": -marginal_effect(z[misses].reshape(-1, 1), now[misses]),
    }

def rhythm(table, shooter, n_shuffles=N_SHUFFLES, n_boot=N_BOOT):
    t = ordered(table[table["shooter"] == shooter])
    made = t["made"].to_numpy(dtype=float)
    current, previous = history(t, 1)
    wait = waits(t, current, previous)
    keep = ~np.isnan(wait)
    current, previous, wait = current[keep], previous[keep], wait[keep]
    z = (wait - wait.mean()) / wait.std()
    observed = rhythm_statistics(made, current, previous, wait, z)
    rng = np.random.default_rng(SEED)
    groups = block_groups(block_ids(t))
    nulls = [rhythm_statistics(shuffle_within(made, groups, rng), current, previous, wait, z) for _ in range(n_shuffles)]
    result = {"shooter": shooter, "pairs": len(current)}
    for name, value in observed.items():
        null = np.array([n[name] for n in nulls])
        low, high = pair_interval(lambda i: rhythm_statistics(made, current[i], previous[i], wait[i], z[i])[name],
                                  t, current, n_boot)
        result |= {name: value, f"{name}_low": low, f"{name}_high": high,
                   f"{name}_shuffle_mean": float(null.mean()), f"{name}_p": two_sided_p(value, null)}
    return result


if __name__ == "__main__":
    import sys
    import time

    from swish_or_brick.config import DATA_DIR, TABLE_PATH

    trial = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sizes = {"n_shuffles": trial, "n_boot": trial} if trial else {}
    table = pd.read_csv(TABLE_PATH)
    start = time.time()
    streaks = pd.DataFrame([streak_test(table, shooter, k, **sizes) for shooter in ["mehmet", "father"] for k in [1, 2, 3]])
    rhythms = pd.DataFrame([rhythm(table, shooter, **sizes) for shooter in ["mehmet", "father"]])
    print(f"A5: {time.time() - start:.0f} s")
    if not trial:
        streaks.to_csv(DATA_DIR / "results_a5.csv", index=False)
        rhythms.to_csv(DATA_DIR / "results_a5_rhythm.csv", index=False)
        print(streaks.round(4).to_string(index=False))
        print(rhythms.round(4).T.to_string(header=False))