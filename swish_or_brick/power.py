from statistics import NormalDist

import numpy as np
import pandas as pd

ALPHA = 0.05
POWER = 0.8
BINS = 5
N_FEATURES = 7

def z(p):
    return NormalDist().inv_cdf(p)

def mde_two_groups(rate, n1, n2, alpha=ALPHA, sides=1, power=POWER):
    spread = np.sqrt(rate * (1 - rate) * (1 / n1 + 1 / n2))
    return float((z(1 - alpha / sides) + z(power)) * spread)

def mde_slope(rate, n, alpha=ALPHA, power=POWER):
    return float((z(1 - alpha / 2) + z(power)) * np.sqrt(rate * (1 - rate) / n))

def power_table(table):
    shots = table[table["made"].notna()]
    rows = []
    for shooter, own in shots.groupby("shooter"):
        n, rate = len(own), own["made"].mean()
        in_bin = n / BINS
        pairs = n - own["session_id"].nunique()
        rows.append({
            "shooter": shooter, "shots": n, "make_rate": rate,
            "best_bin": mde_two_groups(rate, in_bin, n - in_bin),
            "best_bin_holm": mde_two_groups(rate, in_bin, n - in_bin, alpha=ALPHA / N_FEATURES),
            "hot_hand": mde_two_groups(rate, pairs * rate, pairs * (1 - rate), sides=2),
        })
    rows.append({"shooter": "both", "shots": len(shots), "make_rate": shots["made"].mean(),
                 "consistency": mde_slope(shots["made"].mean(), len(shots))})
    return pd.DataFrame(rows)

def power_table(table):
    shots = table[table["made"].notna()]
    rows = []
    for shooter, own in shots.groupby("shooter"):
        n, rate = len(own), own["made"].mean()
        in_bin = n / BINS
        pairs = n - own["session_id"].nunique()
        rows.append({
            "shooter": shooter, "shots": n, "make_rate": rate,
            "best_bin": mde_two_groups(rate, in_bin, n - in_bin),
            "best_bin_holm": mde_two_groups(rate, in_bin, n - in_bin, alpha=ALPHA / N_FEATURES),
            "hot_hand": mde_two_groups(rate, pairs * rate, pairs * (1 - rate), sides=2),
        })
    rows.append({"shooter": "both", "shots": len(shots), "make_rate": shots["made"].mean(),
                 "consistency": mde_slope(shots["made"].mean(), len(shots))})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    from swish_or_brick.config import TABLE_PATH

    result = power_table(pd.read_csv(TABLE_PATH))
    points = ["make_rate", "best_bin", "best_bin_holm", "hot_hand", "consistency"]
    result[points] = (result[points] * 100).round(1)
    print(result.to_string(index=False))