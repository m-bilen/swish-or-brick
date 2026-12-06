import numpy as np
import pandas as pd

from swish_or_brick.geometry import angle

BASKET_SIDE = 1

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