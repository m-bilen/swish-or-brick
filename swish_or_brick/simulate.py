import numpy as np
import pandas as pd

from swish_or_brick.best_range import range_gain
from swish_or_brick.evaluate import SEED, auc_gain, block_test

EFFECTS = [0, 4, 8, 12, 16, 20]
CUTOFF_SETS = 2000
A1B_CUTOFF_SETS = 20_000
HOLM_LEVEL = 1 - 0.05 / 7
SETS_NULL = 1000
SETS = 200
CHECK_SETS = 100
CHECK_SHUFFLES = 100
TARGET = 0.8
SCALES = [1, 2, 4, 8]
NEEDED_EFFECTS = [5, 10, 15, 20]
NEEDED_CUTOFF_SETS = 5000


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

def block_false_positives(statistic, p0, groups, n_sets=CHECK_SETS, n_shuffles=CHECK_SHUFFLES, seed=SEED):
    rng = np.random.default_rng(seed)
    p_values = [block_test(statistic, draw(p0, rng), groups, n=n_shuffles, seed=k)[1] for k in range(n_sets)]
    return float(np.mean(np.array(p_values) <= 0.05))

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
    top = top_fifth(data["x"][:, 0])
    p0 = planted_probability(data["sessions"], data["made"], top, 0)
    return block_false_positives(lambda made: auc_gain(data, made), p0, data["groups"], n_sets, n_shuffles, seed)

def simulate_a1b(data, n_cutoff=A1B_CUTOFF_SETS, n_null=SETS_NULL, n_sets=SETS, seed=SEED):
    rng = np.random.default_rng(seed)
    top = top_fifth(data["values"])
    statistic = lambda made: range_gain(data, made)
    p0 = planted_probability(data["sessions"], data["made"], top, 0)
    null = [statistic(draw(p0, rng)) for _ in range(n_cutoff)]
    cutoff, holm_cutoff = (float(c) for c in np.quantile(null, [0.95, HOLM_LEVEL]))
    rows = []
    for d in EFFECTS:
        p = planted_probability(data["sessions"], data["made"], top, d / 100)
        sets = n_null if d == 0 else n_sets
        gains = np.array([statistic(draw(p, rng)) for _ in range(sets)])
        rows.append({"d": d, "sets": sets, "power": float(np.mean(gains > cutoff)),
                     "power_holm": float(np.mean(gains > holm_cutoff))})
    false_positives = block_false_positives(statistic, p0, data["groups"], seed=seed)
    return pd.DataFrame(rows), cutoff, holm_cutoff, false_positives

def repeat_sessions(rows, m):
    return pd.concat([rows] * m, ignore_index=True)

def simulate_needed(table, shooter, feature="elbow", n_cutoff=NEEDED_CUTOFF_SETS, n_sets=SETS, seed=SEED):
    from swish_or_brick.best_range import range_data

    rng = np.random.default_rng(seed)
    rows = []
    for m in SCALES:
        data = range_data(repeat_sessions(table, m), shooter, feature)
        top = top_fifth(data["values"])
        statistic = lambda made: range_gain(data, made)
        p0 = planted_probability(data["sessions"], data["made"], top, 0)
        null = [statistic(draw(p0, rng)) for _ in range(n_cutoff)]
        cutoff, holm_cutoff = np.quantile(null, [0.95, HOLM_LEVEL])
        for d in NEEDED_EFFECTS:
            p = planted_probability(data["sessions"], data["made"], top, d / 100)
            gains = np.array([statistic(draw(p, rng)) for _ in range(n_sets)])
            rows.append({"scale": m, "shots": len(data["made"]), "d": d,
                         "power": float(np.mean(gains > cutoff)), "power_holm": float(np.mean(gains > holm_cutoff))})
    return pd.DataFrame(rows)

def shots_needed(result, d, column):
    rows = result[result["d"] == d]
    return smallest_effect(rows["shots"].tolist(), rows[column].tolist())


def run_a1a(table, shooter, trial):
    from swish_or_brick.evaluate import model_data
    from swish_or_brick.features import FEATURES

    sizes = {"n_cutoff": trial, "n_null": trial, "n_sets": trial} if trial else {}
    checks = {"n_sets": trial, "n_shuffles": trial} if trial else {}
    data = model_data(table, shooter, FEATURES)
    result, cutoff = simulate_a1a(data, **sizes)
    false_positives = false_positive_rate(data, **checks)
    mde = smallest_effect(result["d"].tolist(), result["power"].tolist())
    print(f"{shooter} A1a: cutoff {cutoff:.4f}, smallest effect {mde:.1f} points, "
          f"block test false positives {false_positives:.2f}")
    return result.assign(shooter=shooter, test="A1a", cutoff=cutoff, false_positives=false_positives)

def run_a1b(table, shooter, trial):
    from swish_or_brick.best_range import range_data

    sizes = {"n_cutoff": trial, "n_null": trial, "n_sets": trial} if trial else {}
    result, cutoff, holm_cutoff, false_positives = simulate_a1b(range_data(table, shooter, "elbow"), **sizes)
    mde = smallest_effect(result["d"].tolist(), result["power"].tolist())
    mde_holm = smallest_effect(result["d"].tolist(), result["power_holm"].tolist())
    print(f"{shooter} A1b: cutoffs {cutoff:.4f} / {holm_cutoff:.4f}, smallest effect {mde:.1f} points, "
          f"with Holm {mde_holm:.1f}, block test false positives {false_positives:.2f}")
    return result.assign(shooter=shooter, test="A1b", cutoff=cutoff, holm_cutoff=holm_cutoff,
                         false_positives=false_positives)

def run_needed(table, shooter, trial):
    sizes = {"n_cutoff": trial, "n_sets": trial} if trial else {}
    result = simulate_needed(table, shooter, **sizes)
    for d in [10, 20]:
        print(f"{shooter}: {d} points needs about {shots_needed(result, d, 'power'):.0f} shots, "
              f"with Holm {shots_needed(result, d, 'power_holm'):.0f}")
    return result.assign(shooter=shooter, test="needed")


if __name__ == "__main__":
    import sys
    import time

    from swish_or_brick.config import DATA_DIR, TABLE_PATH

    test = sys.argv[1] if len(sys.argv) > 1 else "a1a"
    trial = int(sys.argv[2]) if len(sys.argv) > 2 else None
    run = {"a1a": run_a1a, "a1b": run_a1b, "needed": run_needed}[test]
    table = pd.read_csv(TABLE_PATH)
    results = []
    for shooter in ["mehmet", "father"]:
        start = time.time()
        results.append(run(table, shooter, trial))
        print(results[-1].drop(columns=["shooter", "test"]).to_string(index=False))
        print(f"{time.time() - start:.0f} s")
    if not trial:
        pd.concat(results).to_csv(DATA_DIR / f"power_simulation_{test}.csv", index=False)