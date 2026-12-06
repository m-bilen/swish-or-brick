import numpy as np
from scipy.signal import savgol_filter

from swish_or_brick.shots import find_runs

MAX_GAP_MS = 100
SG_WINDOW = {60: 9, 30: 5}
SG_ORDER = 2

def even_grid(t_ms, fps):
    step = 1000 / fps
    return np.arange(t_ms[0], t_ms[-1] + step / 2, step)

def to_grid(t_ms, values, grid, max_gap_ms=MAX_GAP_MS):
    known = np.isfinite(values)
    t, v = t_ms[known], values[known]
    if len(t) < 2:
        return np.full(len(grid), np.nan)
    out = np.interp(grid, t, v, left=np.nan, right=np.nan)
    after = np.clip(np.searchsorted(t, grid, side="right"), 1, len(t) - 1)
    gap = t[after] - t[after - 1]
    exact = np.isin(grid, t)
    out[(gap > max_gap_ms) & ~exact] = np.nan
    return out


def smooth(values, fps):
    window = SG_WINDOW[fps]
    out = np.full(len(values), np.nan)
    for start, end in find_runs(np.isfinite(values)):
        if end - start >= window:
            out[start:end] = savgol_filter(values[start:end], window, SG_ORDER)
    return out