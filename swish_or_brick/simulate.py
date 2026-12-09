import numpy as np
import pandas as pd

from swish_or_brick.evaluate import SEED, auc_gain, block_test

EFFECTS = [0, 4, 8, 12, 16, 20]
CUTOFF_SETS = 2000
SETS_NULL = 1000
SETS = 200
CHECK_SETS = 100
CHECK_SHUFFLES = 100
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

def draw(probability, rng):
    return (rng.random(len(probability)) < probability).astype(int)

def detection_rate(statistic, probability, cutoff, n_sets, rng):
    return float(np.mean([statistic(draw(probability, rng)) > cutoff for _ in range(n_sets)]))

def smallest_effect(effects, rates, target=TARGET):
    for i in range(1, len(effects)):
        if rates[i] >= target:
            share = (target - rates[i - 1]) / (rates[i] - rates[i - 1])
            return effects[i - 1] + share * (effects[i] - effects[i - 1])
    return np.nan

def simulate_a1a(data, n_cutoff=CUTOFF_SETS, n_null=SETS_NULL, n_sets=SETS, seed=SEED):
    rng = np.random.default_rng(seed)
    top = top_fifth(data["x"][:, 0])
    statistic = lambda made: auc_gain(data, made)
    p0 = planted_probability(data["sessions"], data["made"], top, 0)
    cutoff = float(np.quantile([statistic(draw(p0, rng)) for _ in range(n_cutoff)], 0.95))
    rows = []
    for d in EFFECTS:
        p = planted_probability(data["sessions"], data["made"], top, d / 100)
        sets = n_null if d == 0 else n_sets
        rows.append({"d": d, "sets": sets, "power": detection_rate(statistic, p, cutoff, sets, rng)})
    return pd.DataFrame(rows), cutoff

def false_positive_rate(data, n_sets=CHECK_SETS, n_shuffles=CHECK_SHUFFLES, seed=SEED):
    rng = np.random.default_rng(seed)
    top = top_fifth(data["x"][:, 0])
    p0 = planted_probability(data["sessions"], data["made"], top, 0)
    statistic = lambda made: auc_gain(data, made)
    p_values = [block_test(statistic, draw(p0, rng), data["groups"], n=n_shuffles, seed=k)[1] for k in range(n_sets)]
    return float(np.mean(np.array(p_values) <= 0.05))


if __name__ == "__main__":
    import sys
    import time

    from swish_or_brick.config import SIMULATION_PATH, TABLE_PATH
    from swish_or_brick.evaluate import model_data
    from swish_or_brick.features import FEATURES

    trial = int(sys.argv[1]) if len(sys.argv) > 1 else None
    power_sizes = {"n_cutoff": trial, "n_null": trial, "n_sets": trial} if trial else {}
    check_sizes = {"n_sets": trial, "n_shuffles": trial} if trial else {}
    table = pd.read_csv(TABLE_PATH)
    results = []
    for shooter in ["mehmet", "father"]:
        start = time.time()
        data = model_data(table, shooter, FEATURES)
        result, cutoff = simulate_a1a(data, **power_sizes)
        false_positives = false_positive_rate(data, **check_sizes)
        results.append(result.assign(shooter=shooter, test="A1a", cutoff=cutoff, false_positives=false_positives))
        mde = smallest_effect(result["d"].tolist(), result["power"].tolist())
        print(f"{shooter} A1a: cutoff {cutoff:.4f}, smallest effect {mde:.1f} points, "
              f"block test false positives {false_positives:.2f}, {time.time() - start:.0f} s")
        print(result.to_string(index=False))
    if not trial:
        pd.concat(results).to_csv(SIMULATION_PATH, index=False)