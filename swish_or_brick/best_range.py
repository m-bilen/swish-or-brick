import numpy as np

from swish_or_brick.evaluate import block_groups, block_ids

BINS = 5
MIDDLE = 2
ALPHA = 0.05


def bin_edges(values, bins=BINS):
    return np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])

def best_bin(bin_of, made, bins=BINS):
    rates = np.array([made[bin_of == b].mean() if (bin_of == b).any() else -1.0 for b in range(bins)])
    tied = np.flatnonzero(rates == rates.max())
    return int(min(tied, key=lambda b: (abs(b - MIDDLE), b)))

def range_data(table, shooter, feature):
    rows = table[(table["shooter"] == shooter) & table["made"].notna()].dropna(subset=[feature])
    values = rows[feature].to_numpy()
    sessions = rows["session_id"].to_numpy()
    folds = []
    for session in np.unique(sessions):
        test = sessions == session
        folds.append((test, np.digitize(values, bin_edges(values[~test]))))
    return {
        "values": values,
        "made": rows["made"].to_numpy().astype(int),
        "sessions": sessions,
        "folds": folds,
        "groups": block_groups(block_ids(rows)),
    }

def in_chosen_bin(data, made):
    inside = np.zeros(len(made), dtype=bool)
    for test, bin_of in data["folds"]:
        chosen = best_bin(bin_of[~test], made[~test])
        inside[test] = bin_of[test] == chosen
    return inside

def range_gain(data, made):
    inside = in_chosen_bin(data, made)
    return float(made[inside].mean() - made[~inside].mean())

def sessions_better(data, made):
    inside = in_chosen_bin(data, made)
    better = 0
    for test, _ in data["folds"]:
        a, b = made[test & inside], made[test & ~inside]
        better += int(len(a) > 0 and len(b) > 0 and a.mean() > b.mean())
    return better

def range_on_all_sessions(data, made):
    edges = bin_edges(data["values"])
    chosen = best_bin(np.digitize(data["values"], edges), made)
    bounds = np.concatenate([[-np.inf], edges, [np.inf]])
    return float(bounds[chosen]), float(bounds[chosen + 1])

def holm(p_values, alpha=ALPHA):
    p_values = np.asarray(p_values)
    passed = np.zeros(len(p_values), dtype=bool)
    for rank, i in enumerate(np.argsort(p_values)):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        passed[i] = True
    return passed

def session_centered(table, features):
    medians = table.groupby("session_id")[features].transform("median")
    return table.assign(**{name: table[name] - medians[name] for name in features})