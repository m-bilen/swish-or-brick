import numpy as np
import pandas as pd

from swish_or_brick.geometry import angle
from swish_or_brick.signals import KNEE_WINDOW_MS

BASKET_SIDE = 1
KNEE_DROP_DEG = 5
AT_RELEASE = ["elbow", "upper_arm", "trunk_lean"]

def xy(sig, name):
    return sig[[f"{name}_x", f"{name}_y"]].to_numpy()

def value_at(t_ms, values, t):
    return float(np.interp(t, t_ms, values, left=np.nan, right=np.nan))

def lean(shoulder, hip, basket_side=BASKET_SIDE):
    dx = (shoulder[:, 0] - hip[:, 0]) * basket_side
    dy = hip[:, 1] - shoulder[:, 1]
    return np.degrees(np.arctan2(dx, dy))

def joint_angles(sig):
    shoulder, elbow, wrist = xy(sig, "right_shoulder"), xy(sig, "right_elbow"), xy(sig, "right_wrist")
    hip, knee, ankle = xy(sig, "right_hip"), xy(sig, "right_knee"), xy(sig, "right_ankle")
    return pd.DataFrame({
        "t_ms": sig["t_ms"].to_numpy(),
        "elbow": angle(shoulder, elbow, wrist),
        "upper_arm": angle(hip, shoulder, elbow),
        "knee": angle(hip, knee, ankle),
        "trunk_lean": lean(shoulder, hip),
    })

def at_release(angles, release_ms, names=AT_RELEASE):
    t = angles["t_ms"].to_numpy()
    return {name: value_at(t, angles[name].to_numpy(), release_ms) for name in names}

def local_minima(values):
    middle = values[1:-1]
    is_min = (middle < values[:-2]) & (middle <= values[2:])
    return np.flatnonzero(is_min) + 1

def knee_bend(t_ms, knee, start_ms, release_ms):
    in_window = (t_ms >= start_ms - KNEE_WINDOW_MS) & (t_ms <= release_ms)
    at_rel = value_at(t_ms, knee, release_ms)
    if np.isnan(at_rel) or np.isnan(knee[in_window]).any():
        return np.nan, np.nan
    deep = [i for i in local_minima(knee) if in_window[i] and knee[i] <= at_rel - KNEE_DROP_DEG]
    if deep:
        i = deep[-1]
    else:
        window = np.flatnonzero(in_window)
        i = window[np.argmin(knee[window])]
    return float(knee[i]), float(release_ms - t_ms[i])