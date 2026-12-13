import numpy as np
import pandas as pd

from swish_or_brick.consistency import MAD_SCALE
from swish_or_brick.features import (FEATURES, all_features, joint_angles, landmark_columns, torso_length,
                                     visible_xy, xy)
from swish_or_brick.signals import LANDMARKS, shot_signals

STILL_FROM_MS = 500
STILL_TO_MS = 2500
SPEED_WINDOW_MS = 100
ANGLES = ["elbow", "upper_arm", "knee", "trunk_lean"]


def robust_sd(values):
    values = values[~np.isnan(values)]
    return float(MAD_SCALE * np.median(np.abs(values - np.median(values))))

def shifted_release(shots, fps, frames):
    step = shots["video_file"].map(fps).astype(float)
    return shots.assign(release_ms=shots["release_ms"] + frames * 1000 / step)

def timing_change(original, earlier, later):
    keyed = [frame.set_index("shot_id")[FEATURES] for frame in (original, earlier, later)]
    return ((keyed[1] - keyed[0]).abs() + (keyed[2] - keyed[0]).abs()) / 2

def timing_summary(change, original, table, fps):
    keyed = table.set_index("shot_id")
    values = original.set_index("shot_id")[FEATURES].loc[keyed.index]
    change = change.loc[keyed.index]
    group = keyed["video_file"].map(fps).rename("fps")
    rows = []
    for rate, shots in keyed.groupby(group):
        spread = values.loc[shots.index].groupby([shots["session_id"], shots["shooter"]]).agg(
            lambda s: robust_sd(s.to_numpy())).median()
        moved = change.loc[shots.index].median()
        for name in FEATURES:
            rows.append({"fps": rate, "feature": name, "change_per_frame": moved[name],
                         "shot_to_shot_spread": spread[name], "ratio": moved[name] / spread[name]})
    return pd.DataFrame(rows)

def still_frames(landmarks):
    return landmarks[(landmarks["t_ms"] >= STILL_FROM_MS) & (landmarks["t_ms"] <= STILL_TO_MS)]

def wrist_speeds(sig, torso, window_ms=SPEED_WINDOW_MS):
    t = sig["t_ms"].to_numpy()
    wrist = xy(sig, "right_wrist")
    step = max(1, int(round(window_ms / (t[1] - t[0]))))
    moved = np.hypot(*(wrist[step:] - wrist[:-step]).T)
    return moved / (window_ms / 1000) / torso

def still_check(frames, fps):
    torso = torso_length(frames)
    sig = shot_signals(frames, fps, LANDMARKS)
    angles = joint_angles(sig)
    row = {name: float(np.nanstd(angles[name])) for name in ANGLES}
    row["wrist_speed"] = float(np.nanmedian(wrist_speeds(sig, torso)))
    wrist = np.column_stack(visible_xy(frames, "right_wrist"))
    row["wrist_range"] = float(np.nanmax(np.ptp(wrist, axis=0)) / torso)
    left = np.column_stack(visible_xy(frames, "left_shoulder"))
    right = np.column_stack(visible_xy(frames, "right_shoulder"))
    row["shoulder_separation"] = float(np.nanmedian(np.linalg.norm(left - right, axis=1)) / torso)
    return row


if __name__ == "__main__":
    from swish_or_brick.ball_all import part_path
    from swish_or_brick.config import DATA_DIR, RELEASES_PATH, SESSIONS_PATH, TABLE_PATH
    from swish_or_brick.extract import landmarks_path
    from swish_or_brick.features import torso_lengths, video_fps
    from swish_or_brick.labeler import shots_to_label

    sessions = pd.read_csv(SESSIONS_PATH)
    videos = sessions["video_file"].unique()
    fps = video_fps(sessions)
    columns = landmark_columns() + [f"left_shoulder_{a}" for a in "xyv"]
    landmarks = {v: pd.read_parquet(landmarks_path(v), columns=columns) for v in videos}

    still = pd.DataFrame([{"video_file": v, "session_id": sessions.loc[sessions["video_file"] == v, "session_id"].iloc[0],
                           "fps": fps[v]} | still_check(still_frames(landmarks[v]), fps[v]) for v in videos])
    still.to_csv(DATA_DIR / "reliability_still.csv", index=False)
    print(still.round(3).to_string(index=False))

    balls = {v: pd.read_parquet(part_path(v)) for v in videos}
    torsos = torso_lengths(sessions, landmarks)
    shots = shots_to_label(pd.read_csv(RELEASES_PATH))
    original, earlier, later = (all_features(shifted_release(shots, fps, k), landmarks, balls, fps, torsos)
                                for k in (0, -1, 1))
    timing = timing_summary(timing_change(original, earlier, later), original, pd.read_csv(TABLE_PATH), fps)
    timing.to_csv(DATA_DIR / "reliability_timing.csv", index=False)
    print(timing.round(3).to_string(index=False))