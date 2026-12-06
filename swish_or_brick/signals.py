import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from swish_or_brick.shots import find_runs

MAX_GAP_MS = 100
SG_WINDOW = {60: 9, 30: 5}
SG_ORDER = 2
MIN_VISIBILITY = 0.5
KNEE_WINDOW_MS = 1000
PAD_MS = 200
LANDMARKS = ["right_shoulder", "right_elbow", "right_wrist", "right_index", "right_hip", "right_knee", "right_ankle"]

def even_grid(t_ms, fps):
    step = 1000 / fps
    count = int(np.floor((t_ms[-1] - t_ms[0]) / step + 1e-9)) + 1
    return np.minimum(t_ms[0] + step * np.arange(count), t_ms[-1])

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

def visible_xy(df, name, min_visibility=MIN_VISIBILITY):
    seen = df[f"{name}_v"].to_numpy() >= min_visibility
    x = np.where(seen, df[f"{name}_x"].to_numpy(), np.nan)
    y = np.where(seen, df[f"{name}_y"].to_numpy(), np.nan)
    return x, y

def shot_frames(df, start_ms, release_ms):
    first = start_ms - KNEE_WINDOW_MS - PAD_MS
    last = release_ms + PAD_MS
    return df[(df["t_ms"] >= first) & (df["t_ms"] <= last)]

def shot_signals(frames, fps, names=LANDMARKS):
    t = frames["t_ms"].to_numpy()
    grid = even_grid(t, fps)
    columns = {"t_ms": grid}
    for name in names:
        for axis, values in zip("xy", visible_xy(frames, name)):
            columns[f"{name}_{axis}"] = smooth(to_grid(t, values, grid), fps)
    return pd.DataFrame(columns)