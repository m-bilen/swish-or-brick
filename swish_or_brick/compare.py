import numpy as np
import pandas as pd

from swish_or_brick.evaluate import SEED
from swish_or_brick.features import FEATURES
from swish_or_brick.results import N_BOOT


def session_differences(table, features=FEATURES):
    medians = table.groupby(["session_id", "shooter"])[features].median()
    return medians.xs("father", level="shooter") - medians.xs("mehmet", level="shooter")

def shooter_difference(table, features=FEATURES, n_boot=N_BOOT, seed=SEED):
    differences = session_differences(table, features)
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame([differences.iloc[rng.integers(0, len(differences), len(differences))].mean()
                          for _ in range(n_boot)])
    return pd.DataFrame({"feature": features, "father_minus_mehmet": differences.mean().to_numpy(),
                         "low": draws.quantile(0.025).to_numpy(), "high": draws.quantile(0.975).to_numpy(),
                         "sessions": differences.notna().sum().to_numpy()})


if __name__ == "__main__":
    from swish_or_brick.config import DATA_DIR, TABLE_PATH

    result = shooter_difference(pd.read_csv(TABLE_PATH))
    result.to_csv(DATA_DIR / "results_a3.csv", index=False)
    print(result.round(3).to_string(index=False))
    print("Best ranges: no range holds for either shooter (A1b, A2b), so there is nothing to compare.")