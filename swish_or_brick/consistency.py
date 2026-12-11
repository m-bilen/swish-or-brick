import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.linear_model import LogisticRegression

from swish_or_brick.evaluate import N_SHUFFLES, SEED, block_groups, block_ids, shuffle_within
from swish_or_brick.features import FEATURES
from swish_or_brick.results import N_BOOT, NO_KNEE, SESSIONS_30_FPS, bootstrap_samples

MAD_SCALE = 1.4826
GROUP = ["session_id", "shooter"]
MIN_COVARIANCE_SHOTS = 20


def robust_z(values, reference):
    median = np.nanmedian(reference)
    spread = MAD_SCALE * np.nanmedian(np.abs(reference - median))
    return (values - median) / spread

def shooter_session_z(table, features=FEATURES):
    z = table[features].copy()
    for _, idx in table.groupby(GROUP).groups.items():
        for name in features:
            values = table.loc[idx, name].to_numpy()
            z.loc[idx, name] = robust_z(values, values)
    return z

def other_session_z(table, features=FEATURES):
    z = table[features].copy()
    for (session, shooter), idx in table.groupby(GROUP).groups.items():
        others = table[(table["shooter"] == shooter) & (table["session_id"] != session)]
        for name in features:
            z.loc[idx, name] = robust_z(table.loc[idx, name].to_numpy(), others[name].to_numpy())
    return z

def mean_abs(z, features=FEATURES):
    return z[features].abs().mean(axis=1, skipna=False)

def mahalanobis(table, features=FEATURES, seed=SEED):
    distance = pd.Series(np.nan, index=table.index)
    for _, idx in table.groupby(GROUP).groups.items():
        rows = table.loc[idx, features].dropna()
        if len(rows) < MIN_COVARIANCE_SHOTS:
            continue
        fit = MinCovDet(random_state=seed).fit(rows.to_numpy())
        distance.loc[rows.index] = np.sqrt(fit.mahalanobis(rows.to_numpy()))
    return distance

def model_rows(table, measure, keep=None):
    rows = table.assign(measure=measure)
    rows = rows[rows["made"].notna() & rows["measure"].notna()]
    if keep is not None:
        rows = rows[keep(rows)]
    key = (rows["session_id"] + "/" + rows["shooter"]).to_numpy()
    shot = rows["shot_number"].to_numpy(dtype=float)
    return {
        "measure": rows["measure"].to_numpy(dtype=float),
        "shot": (shot - shot.mean()) / shot.std(),
        "terms": pd.get_dummies(key).to_numpy(dtype=float),
        "made": rows["made"].to_numpy().astype(int),
        "key": key,
        "groups": block_groups(block_ids(rows)),
        "left_out": int(table["made"].notna().sum() - len(rows)),
    }

def fit(data, measure, idx=None):
    idx = np.arange(len(measure)) if idx is None else idx
    x = np.column_stack([measure[idx], data["shot"][idx], data["terms"][idx]])
    return LogisticRegression(C=np.inf, fit_intercept=False, max_iter=1000).fit(x, data["made"][idx])

def coefficient(data, measure):
    return float(fit(data, measure).coef_[0, 0])

def effect_per_sd(data, measure, idx=None):
    idx = np.arange(len(measure)) if idx is None else idx
    model = fit(data, measure, idx)
    x = np.column_stack([measure[idx], data["shot"][idx], data["terms"][idx]])
    p = model.predict_proba(x)[:, 1]
    return float(model.coef_[0, 0] * np.mean(p * (1 - p)) * measure[idx].std())

def two_sided_test(statistic, values, groups, n=N_SHUFFLES, seed=SEED):
    rng = np.random.default_rng(seed)
    observed = statistic(values)
    null = np.array([statistic(shuffle_within(values, groups, rng)) for _ in range(n)])
    return observed, float((1 + (np.abs(null) >= abs(observed)).sum()) / (1 + n))

def consistency(table, measure, name, n_shuffles=N_SHUFFLES, n_boot=N_BOOT, keep=None, test=True):
    data = model_rows(table, measure, keep)
    values = data["measure"]
    effect = effect_per_sd(data, values)
    samples = bootstrap_samples(data["groups"], data["key"], n_boot)
    low, high = np.percentile([effect_per_sd(data, values, idx) for idx in samples], [2.5, 97.5])
    coef, p = two_sided_test(lambda v: coefficient(data, v), values, data["groups"], n_shuffles) if test \
        else (coefficient(data, values), np.nan)
    return {"measure": name, "shots": len(values), "left_out": data["left_out"], "coefficient": coef,
            "effect_per_sd": effect, "low": float(low), "high": float(high), "p": p}

def direction(table, z, name):
    rows = table.assign(z=z)
    rows = rows[rows["made"].notna() & rows["z"].notna()]
    key = (rows["session_id"] + "/" + rows["shooter"]).to_numpy()
    shot = rows["shot_number"].to_numpy(dtype=float)
    x = np.column_stack([rows["z"], rows["z"] ** 2, (shot - shot.mean()) / shot.std(),
                         pd.get_dummies(key).to_numpy(dtype=float)])
    model = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=1000).fit(x, rows["made"].astype(int))
    return {"feature": name, "z": float(model.coef_[0, 0]), "z_squared": float(model.coef_[0, 1])}


if __name__ == "__main__":
    import sys
    import time

    from swish_or_brick.config import DATA_DIR, TABLE_PATH

    trial = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sizes = {"n_shuffles": trial, "n_boot": trial} if trial else {}
    table = pd.read_csv(TABLE_PATH)
    z = shooter_session_z(table)
    fps30 = lambda rows: rows["session_id"].isin(SESSIONS_30_FPS)
    start = time.time()
    rows = [
        consistency(table, mean_abs(z), "mean |z|, 7 features", **sizes),
        consistency(table, mean_abs(z), "mean |z|, 30 fps only", keep=fps30, test=False, **sizes),
        consistency(table, mean_abs(z), "mean |z|, 60 fps only", keep=lambda r: ~fps30(r), test=False, **sizes),
        consistency(table, mean_abs(z, NO_KNEE), "mean |z|, 5 features (no knee)", **sizes),
        consistency(table, mean_abs(other_session_z(table)), "mean |z| from other sessions", **sizes),
        consistency(table, mahalanobis(table), "Mahalanobis distance", **sizes),
    ] + [consistency(table, z[name].abs(), f"|z| {name}", **sizes) for name in FEATURES]
    print(f"A4: {time.time() - start:.0f} s")
    if not trial:
        result = pd.DataFrame(rows)
        result.to_csv(DATA_DIR / "results_a4.csv", index=False)
        print(result.round(4).to_string(index=False))
        signs = pd.DataFrame([direction(table, z[name], name) for name in FEATURES])
        signs.to_csv(DATA_DIR / "results_a4_direction.csv", index=False)
        print(signs.round(4).to_string(index=False))