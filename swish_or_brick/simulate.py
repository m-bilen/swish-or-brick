import numpy as np
import pandas as pd

from swish_or_brick.evaluate import SEED, auc_gain, block_test

EFFECTS = [0, 4, 8, 12, 16, 20]
SETS_NULL = 1000
SETS = 200
A1A_SHUFFLES = 5000
TARGET = 0.8

def top_fifth(values):
    return values >= np.quantile(values, 0.8)


def planted_probability(sessions, made, top, d):
    p = np.empty(len(made))
    for session in np.unique(sessions):
        inside = sessions == session
        rate, share = made[inside].mean(), top[inside].mean()
        p[inside] = np.where(top[inside], rate + (1 - share) * d, rate - share * d)
    return np.clip(p, 0, 1)

def detection_rate(statistic, probability, cutoff, n_sets, rng):
    hits = [statistic((rng.random(len(probability)) < probability).astype(int)) > cutoff for _ in range(n_sets)]
    return float(np.mean(hits))


def smallest_effect(effects, rates, target=TARGET):
    for i in range(1, len(effects)):
        if rates[i] >= target:
            share = (target - rates[i - 1]) / (rates[i] - rates[i - 1])
            return effects[i - 1] + share * (effects[i] - effects[i - 1])
    return np.nan


def simulate_a1a(data, n_shuffles=A1A_SHUFFLES, n_null=SETS_NULL, n_sets=SETS, seed=SEED):
    rng = np.random.default_rng(seed)
    top = top_fifth(data["x"][:, 0])
    statistic = lambda made: auc_gain(data, made)
    p0 = planted_probability(data["sessions"], data["made"], top, 0)
    null_data = (rng.random(len(p0)) < p0).astype(int)
    _, _, null = block_test(statistic, null_data, data["groups"], n=n_shuffles, seed=seed)
    cutoff = np.quantile(null, 0.95)
    rows = []
    for d in EFFECTS:
        p = planted_probability(data["sessions"], data["made"], top, d / 100)
        sets = n_null if d == 0 else n_sets
        rows.append({"d": d, "sets": sets, "power": detection_rate(statistic, p, cutoff, sets, rng)})
    return pd.DataFrame(rows), cutoff

if __name__ == "__main__":
    import sys
    import time

    from swish_or_brick.config import SIMULATION_PATH, TABLE_PATH
    from swish_or_brick.evaluate import model_data
    from swish_or_brick.features import FEATURES

    trial = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sizes = {"n_shuffles": trial, "n_null": trial, "n_sets": trial} if trial else {}
    table = pd.read_csv(TABLE_PATH)
    results = []
    for shooter in ["mehmet", "father"]:
        start = time.time()
        result, cutoff = simulate_a1a(model_data(table, shooter, FEATURES), **sizes)
        results.append(result.assign(shooter=shooter, test="A1a", cutoff=cutoff))
        mde = smallest_effect(result["d"].tolist(), result["power"].tolist())
        print(f"{shooter} A1a: cutoff {cutoff:.4f}, smallest effect {mde:.1f} points, {time.time() - start:.0f} s")
        print(result.to_string(index=False))
    if not trial:
        pd.concat(results).to_csv(SIMULATION_PATH, index=False)