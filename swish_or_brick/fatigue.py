import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from swish_or_brick.evaluate import BLOCK_SIZE, N_SHUFFLES, SEED, block_groups, block_ids, shuffle_within
from swish_or_brick.features import FEATURES
from swish_or_brick.hot_hand import two_sided_p
from swish_or_brick.results import N_BOOT, bootstrap_samples

PER_SHOTS = 100


def shooter_rows(table, shooter):
    rows = table[(table["shooter"] == shooter) & table["made"].notna()]
    return rows.sort_values(["session_id", "shot_number"]).reset_index(drop=True)

def trend_design(rows):
    return np.column_stack([rows["shot_number"].to_numpy(dtype=float) / PER_SHOTS,
                            pd.get_dummies(rows["session_id"]).to_numpy(dtype=float)])

def trend_effect(x, made):
    model = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=1000).fit(x, made)
    p = model.predict_proba(x)[:, 1]
    return float(model.coef_[0, 0] * np.mean(p * (1 - p)))

def make_rate_trend(table, shooter, n_shuffles=N_SHUFFLES, n_boot=N_BOOT, seed=SEED):
    rows = shooter_rows(table, shooter)
    x, made = trend_design(rows), rows["made"].to_numpy().astype(int)
    sessions = rows["session_id"].to_numpy()
    observed = trend_effect(x, made)
    session_groups = block_groups(sessions)
    rng = np.random.default_rng(seed)
    null = np.array([trend_effect(x, shuffle_within(made, session_groups, rng)) for _ in range(n_shuffles)])
    values = [trend_effect(x[i], made[i]) for i in bootstrap_samples(block_groups(block_ids(rows)), sessions, n_boot, seed)]
    low, high = np.percentile(values, [2.5, 97.5])
    return {"shooter": shooter, "shots": len(rows), "points_per_100_shots": observed * 100,
            "low": float(low) * 100, "high": float(high) * 100, "p": two_sided_p(observed, null)}

def quarter_shift(table, shooter, features=FEATURES, n_boot=N_BOOT, seed=SEED):
    rows = table[table["shooter"] == shooter]
    shifts = {}
    for session, own in rows.groupby("session_id"):
        last = own["shot_number"].max()
        first = own[own["shot_number"] <= last / 4][features].median()
        end = own[own["shot_number"] > 3 * last / 4][features].median()
        shifts[session] = end - first
    shifts = pd.DataFrame(shifts).T
    rng = np.random.default_rng(seed)
    draws = [shifts.iloc[rng.integers(0, len(shifts), len(shifts))].mean() for _ in range(n_boot)]
    draws = pd.DataFrame(draws)
    return pd.DataFrame({"shooter": shooter, "feature": features, "last_minus_first_quarter": shifts.mean().to_numpy(),
                         "low": draws.quantile(0.025).to_numpy(), "high": draws.quantile(0.975).to_numpy()})

def block_spread(made, sessions, blocks):
    spread = 0.0
    for session in np.unique(sessions):
        inside = sessions == session
        rate = made[inside].mean()
        for block in np.unique(blocks[inside]):
            own = inside & (blocks == block)
            spread += own.sum() * (made[own].mean() - rate) ** 2
    return spread

def form_periods(table, shooter, n_shuffles=N_SHUFFLES, seed=SEED):
    rows = shooter_rows(table, shooter)
    made = rows["made"].to_numpy(dtype=float)
    sessions = rows["session_id"].to_numpy()
    blocks = ((rows["shot_number"] - 1) // BLOCK_SIZE).to_numpy()
    observed = block_spread(made, sessions, blocks)
    rng = np.random.default_rng(seed)
    session_groups = block_groups(sessions)
    null = np.array([block_spread(shuffle_within(made, session_groups, rng), sessions, blocks) for _ in range(n_shuffles)])
    return {"shooter": shooter, "block_spread": observed, "shuffle_mean": float(null.mean()),
            "ratio": observed / float(null.mean()), "p": float((1 + (null >= observed).sum()) / (1 + n_shuffles))}


if __name__ == "__main__":
    import sys
    import time

    from swish_or_brick.config import DATA_DIR, TABLE_PATH

    trial = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sizes = {"n_shuffles": trial, "n_boot": trial} if trial else {}
    table = pd.read_csv(TABLE_PATH)
    start = time.time()
    shooters = ["mehmet", "father"]
    trends = pd.DataFrame([make_rate_trend(table, s, **sizes) for s in shooters])
    shifts = pd.concat([quarter_shift(table, s, n_boot=sizes.get("n_boot", N_BOOT)) for s in shooters])
    periods = pd.DataFrame([form_periods(table, s, n_shuffles=sizes.get("n_shuffles", N_SHUFFLES)) for s in shooters])
    print(f"A6: {time.time() - start:.0f} s")
    if not trial:
        trends.to_csv(DATA_DIR / "results_a6.csv", index=False)
        shifts.to_csv(DATA_DIR / "results_a6_features.csv", index=False)
        periods.to_csv(DATA_DIR / "results_a6_form_periods.csv", index=False)
        print(trends.round(4).to_string(index=False))
        print(shifts.round(4).to_string(index=False))
        print(periods.round(4).to_string(index=False))