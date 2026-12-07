import numpy as np
import pandas as pd

from swish_or_brick.geometry import angle
from swish_or_brick.signals import KNEE_WINDOW_MS, LANDMARKS, shot_frames, shot_signals, visible_xy
from swish_or_brick.ball import MIN_CONF

WRIST_WINDOW_MS = 100
BASKET_SIDE = 1
KNEE_DROP_DEG = 5
AT_RELEASE = ["elbow", "upper_arm", "trunk_lean"]
FEATURES = ["elbow", "upper_arm", "knee_bend", "trunk_lean", "release_height", "wrist_speed", "knee_to_release_ms"]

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

def torso_length(frames):
    shoulder = np.column_stack(visible_xy(frames, "right_shoulder"))
    hip = np.column_stack(visible_xy(frames, "right_hip"))
    return float(np.nanmedian(np.linalg.norm(shoulder - hip, axis=1)))

def has_gap(t_ms, values, t0, t1):
    inside = (t_ms >= t0) & (t_ms <= t1)
    return bool(np.isnan(values[inside]).any())

def wrist_speed(sig, release_ms, torso, window_ms=WRIST_WINDOW_MS):
    t = sig["t_ms"].to_numpy()
    wrist = xy(sig, "right_wrist")
    start = release_ms - window_ms
    if has_gap(t, wrist[:, 0], start, release_ms) or has_gap(t, wrist[:, 1], start, release_ms):
        return np.nan
    dx = value_at(t, wrist[:, 0], release_ms) - value_at(t, wrist[:, 0], start)
    dy = value_at(t, wrist[:, 1], release_ms) - value_at(t, wrist[:, 1], start)
    return float(np.hypot(dx, dy) / (window_ms / 1000) / torso)

def ball_y_at(t_ms, y, release_ms, frame_ms):
    before = (t_ms <= release_ms) & (t_ms >= release_ms - frame_ms)
    after = (t_ms > release_ms) & (t_ms <= release_ms + frame_ms)
    if before.any() and after.any():
        i, j = np.flatnonzero(before)[-1], np.flatnonzero(after)[0]
        return value_at(t_ms[[i, j]], y[[i, j]], release_ms)
    near = np.flatnonzero(before | after)
    if len(near) == 0:
        return np.nan
    k = near[np.argmin(np.abs(t_ms[near] - release_ms))]
    return float(y[k])

def release_height(sig, ball, release_ms, fps, torso, min_conf=MIN_CONF):
    ankle_y = value_at(sig["t_ms"].to_numpy(), sig["right_ankle_y"].to_numpy(), release_ms)
    seen = ball[ball["conf"] >= min_conf].sort_values("t_ms")
    ball_y = ball_y_at(seen["t_ms"].to_numpy(), seen["ball_y"].to_numpy(), release_ms, 1000 / fps)
    return float((ankle_y - ball_y) / torso)

def landmark_columns(names=LANDMARKS):
    return ["frame", "t_ms"] + [f"{n}_{a}" for n in names for a in "xyv"]   

def shooter_frames(landmarks, start_frame, end_frame):
    return landmarks[(landmarks["frame"] >= start_frame) & (landmarks["frame"] < end_frame)]

def torso_lengths(sessions, landmarks):
    parts = {}
    for row in sessions.itertuples():
        frames = shooter_frames(landmarks[row.video_file], row.start_frame, row.end_frame)
        parts.setdefault((row.session_id, row.shooter), []).append(frames)
    return {key: torso_length(pd.concat(frames)) for key, frames in parts.items()}

def shot_features(landmarks, ball, start_ms, release_ms, fps, torso):
    sig = shot_signals(shot_frames(landmarks, start_ms, release_ms), fps)
    angles = joint_angles(sig)
    knee, knee_ms = knee_bend(angles["t_ms"].to_numpy(), angles["knee"].to_numpy(), start_ms, release_ms)
    values = at_release(angles, release_ms) | {
        "knee_bend": knee,
        "release_height": release_height(sig, ball, release_ms, fps, torso),
        "wrist_speed": wrist_speed(sig, release_ms, torso),
        "knee_to_release_ms": knee_ms,
    }
    return {name: values[name] for name in FEATURES}

def video_fps(sessions):
    return dict(zip(sessions["video_file"], sessions["fps"]))

def all_features(shots, landmarks, balls, fps, torsos):
    rows = []
    for shot in shots.itertuples():
        ball = balls[shot.video_file]
        ball = ball[ball["start_frame"] == shot.start_frame]
        values = shot_features(landmarks[shot.video_file], ball, shot.start_ms, shot.release_ms,
                               fps[shot.video_file], torsos[(shot.session_id, shot.shooter)])
        rows.append({"shot_id": shot.shot_id} | values)
    return pd.DataFrame(rows)


def missing_counts(features, shots):
    keyed = features.merge(shots[["shot_id", "session_id", "shooter"]], on="shot_id")
    return keyed[FEATURES].isna().groupby([keyed["session_id"], keyed["shooter"]]).sum()


if __name__ == "__main__":
    import sys

    from swish_or_brick.ball_all import part_path
    from swish_or_brick.config import FEATURES_PATH, RELEASES_PATH, SESSIONS_PATH
    from swish_or_brick.extract import landmarks_path
    from swish_or_brick.labeler import shots_to_label

    shots = shots_to_label(pd.read_csv(RELEASES_PATH))
    trial = len(sys.argv) > 1
    if trial:
        shots = shots.head(int(sys.argv[1]))
    sessions = pd.read_csv(SESSIONS_PATH)
    videos = sessions["video_file"].unique()
    landmarks = {v: pd.read_parquet(landmarks_path(v), columns=landmark_columns()) for v in videos}
    balls = {v: pd.read_parquet(part_path(v)) for v in videos}
    features = all_features(shots, landmarks, balls, video_fps(sessions), torso_lengths(sessions, landmarks))
    if not trial:
        features.to_csv(FEATURES_PATH, index=False)
    print(features.head().to_string())
    print(missing_counts(features, shots).to_string())