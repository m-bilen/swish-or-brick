import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from swish_or_brick.ball import MIN_CONF
from swish_or_brick.pose import CONNECTIONS, points_from_table

BEFORE_MS = 1000
AFTER_MS = 600
SOURCE_FPS = 60
FRAME_MS = 33
KNEE_HOLD = 30
RELEASE_HOLD = 24
END_HOLD = 36
TAG_MS = 300
TRAIL = 8
PAD = 0.08
PANEL = (360, 540)
GAP = 6
MIN_VISIBILITY = 0.5
SEEK_LEAD_MS = 3000

BACKGROUND = (13, 17, 23)
COLOURS = {"mehmet": (51, 140, 237), "father": (231, 102, 36)}
NAMES = {"mehmet": "Mehmet", "father": "Selçuk"}
OUTCOME = {1: "SWISH", 0: "BRICK"}
BODY_CONNECTIONS = [(a, b) for a, b in CONNECTIONS if a >= 11 and b >= 11]
RIGHT_SIDE = {12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}
POSE_NAMES = ["nose", "right_shoulder", "right_elbow", "right_wrist", "right_index",
              "right_hip", "right_knee", "right_ankle", "right_foot_index"]
POSE_COLUMNS = ["frame", "t_ms"] + [f"{n}_{a}" for n in POSE_NAMES for a in "xyv"]
FONTS = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"]


def nearest_row(landmarks, t_ms):
    return landmarks.iloc[int(np.argmin(np.abs(landmarks["t_ms"].to_numpy() - t_ms)))]

def ball_after_release(balls, table, after_ms=AFTER_MS, min_conf=MIN_CONF):
    found = balls[balls["conf"] >= min_conf].merge(
        table[["video_file", "start_frame", "shot_id", "release_ms"]], on=["video_file", "start_frame"])
    after = found[(found["t_ms"] > found["release_ms"]) & (found["t_ms"] <= found["release_ms"] + after_ms)]
    return after.groupby("shot_id").size().reindex(table["shot_id"], fill_value=0)

def pick_demo_shots(table, fps, ball_counts):
    made = table[(table["made"] == 1) & table["session_id"].map(fps).eq(SOURCE_FPS)]
    made = made.assign(balls=made["shot_id"].map(ball_counts))
    best = made.sort_values(["balls", "shot_id"], ascending=[False, True]).groupby(["session_id", "shooter"]).head(1)
    both = best.groupby("session_id").filter(lambda s: set(s["shooter"]) == {"mehmet", "father"})
    session = both.groupby("session_id")["balls"].min().sort_values(ascending=False, kind="stable").index[0]
    return both[both["session_id"] == session].set_index("shooter").loc[["mehmet", "father"]].reset_index()

def crop_box(roi, points, frame_size, aspect=PANEL[0] / PANEL[1], pad=PAD):
    x, y, size = roi[:3]
    xs = np.r_[x, x + size, points[:, 0]] if len(points) else np.r_[x, x + size]
    ys = np.r_[y, y + size, points[:, 1]] if len(points) else np.r_[y, y + size]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
    w, h = max(w, h * aspect), max(h, w / aspect)
    width, height = frame_size
    w, h = min(w, width), min(h, height)
    w, h = min(w, h * aspect), min(h, w / aspect)
    cx = np.clip((x0 + x1) / 2, w / 2, width - w / 2)
    cy = np.clip((y0 + y1) / 2, h / 2, height - h / 2)
    return int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2))

def tags(t_ms, release_ms, show_ms=TAG_MS):
    return ["release"] if -1e-6 <= t_ms - release_ms < show_ms else []

def timeline(knee_dt=None, before_ms=BEFORE_MS, after_ms=AFTER_MS, fps=SOURCE_FPS, knee_hold=KNEE_HOLD,
             release_hold=RELEASE_HOLD, end_hold=END_HOLD):
    offsets = np.round(np.arange(-before_ms, after_ms + 1e-9, 1000 / fps), 6)
    steps = [(dt, None) for dt in offsets]
    at_release = int(np.argmin(np.abs(offsets)))
    steps[at_release + 1:at_release + 1] = [(offsets[at_release], "release")] * release_hold
    if knee_dt is not None and not np.isnan(knee_dt):
        at_knee = int(np.argmin(np.abs(offsets - knee_dt)))
        steps[at_knee + 1:at_knee + 1] = [(offsets[at_knee], "knee")] * knee_hold
    return steps + [(offsets[-1], "end")] * end_hold

def pose_points(row, names=POSE_NAMES, min_visibility=MIN_VISIBILITY):
    points = np.array([[row[f"{n}_x"], row[f"{n}_y"]] for n in names], dtype=float)
    seen = np.array([row[f"{n}_v"] for n in names], dtype=float) >= min_visibility
    points[~seen] = np.nan
    return points

def normalized(points, names=POSE_NAMES):
    hip, shoulder = points[names.index("right_hip")], points[names.index("right_shoulder")]
    out = (points - hip) / np.linalg.norm(shoulder - hip)
    out[:, 1] *= -1
    return out

def median_pose(poses):
    return np.nanmedian(np.stack(poses), axis=0)

def shooter_poses(table, landmarks):
    poses = {}
    for shot in table.itertuples():
        frames = landmarks[shot.video_file]
        moments = {"release": shot.release_ms, "knee": shot.release_ms - shot.knee_to_release_ms}
        for moment, t_ms in moments.items():
            if np.isnan(t_ms):
                continue
            row = nearest_row(frames, t_ms)
            if abs(row["t_ms"] - t_ms) > 1000 / SOURCE_FPS:
                continue
            points = pose_points(row)
            if np.isnan(points[[POSE_NAMES.index("right_hip"), POSE_NAMES.index("right_shoulder")]]).any():
                continue
            poses.setdefault((shot.shooter, moment), []).append(normalized(points))
    return {key: median_pose(value) for key, value in poses.items()}


def font(size):
    for path in FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)

def draw_skeleton(frame, points, colour):
    bgr = colour[::-1]
    width = max(2, round(frame.shape[1] / 300))
    for a, b in BODY_CONNECTIONS:
        if points[a, 2] < MIN_VISIBILITY or points[b, 2] < MIN_VISIBILITY:
            continue
        right = a in RIGHT_SIDE and b in RIGHT_SIDE
        p1, p2 = tuple(int(v) for v in points[a, :2]), tuple(int(v) for v in points[b, :2])
        cv2.line(frame, p1, p2, bgr if right else (200, 200, 200), width if right else max(1, width // 2), cv2.LINE_AA)
    for i in RIGHT_SIDE:
        if points[i, 2] >= MIN_VISIBILITY:
            cv2.circle(frame, tuple(int(v) for v in points[i, :2]), width + 2, bgr, -1, cv2.LINE_AA)

def draw_ball(frame, trail):
    for i, (x, y, size) in enumerate(trail):
        last = i == len(trail) - 1
        radius = int(size / 2) if last else max(3, int(size / 8))
        cv2.circle(frame, (int(x), int(y)), radius, (255, 255, 255), 3 if last else -1, cv2.LINE_AA)

def label(draw, xy, text, fill, size, background=None):
    f = font(size)
    if background is not None:
        box = draw.textbbox(xy, text, font=f)
        draw.rounded_rectangle((box[0] - 8, box[1] - 5, box[2] + 8, box[3] + 5), radius=6, fill=background)
    draw.text(xy, text, font=f, fill=fill)

def panel_overlay(panel, shot, active, end):
    image = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    colour = COLOURS[shot.shooter]
    label(draw, (14, 12), NAMES[shot.shooter], (255, 255, 255), 24, background=colour)
    y = PANEL[1] - 46
    if "knee" in active:
        label(draw, (14, y), f"deepest knee {shot.knee_bend:.0f}°", (255, 255, 255), 20, background=(0, 0, 0))
    if "release" in active:
        label(draw, (14, y), f"release · elbow {shot.elbow:.0f}°", (255, 255, 255), 20, background=(0, 0, 0))
    if end:
        label(draw, (PANEL[0] // 2 - 62, PANEL[1] // 2 - 30), OUTCOME[int(shot.made)], (255, 255, 255), 40,
              background=colour)
    return np.asarray(image)


def matching_frame(t_ms, times, frames, tolerance_ms=2.0):
    i = int(np.argmin(np.abs(times - t_ms)))
    return int(frames[i]) if abs(times[i] - t_ms) <= tolerance_ms else None

def read_clip(video_path, times, frames, lead_ms=SEEK_LEAD_MS):
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, times[0] - lead_ms))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if t_ms > times[-1] + 1:
                break
            index = matching_frame(t_ms, times, frames)
            if index is not None:
                yield index, frame
    finally:
        cap.release()

def shot_panels(shot, video_path, landmarks, ball, roi, before_ms=BEFORE_MS, after_ms=AFTER_MS):
    rows = landmarks[(landmarks["t_ms"] >= shot.release_ms - before_ms - 50) &
                     (landmarks["t_ms"] <= shot.release_ms + after_ms + 50)]
    points = points_from_table(rows)
    seen = ball[ball["conf"] >= MIN_CONF]
    probe = cv2.VideoCapture(str(video_path))
    frame_size = (int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)), int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    probe.release()
    box = crop_box(roi, seen[["ball_x", "ball_y"]].to_numpy(), frame_size)
    panels = {}
    by_frame = dict(zip(rows["frame"].astype(int), range(len(rows))))
    for index, frame in read_clip(video_path, rows["t_ms"].to_numpy(), rows["frame"].to_numpy()):
        if index in by_frame:
            draw_skeleton(frame, points[by_frame[index]], COLOURS[shot.shooter])
        trail = seen[seen["frame"] <= index].tail(TRAIL)
        if len(trail) and index - trail["frame"].iloc[-1] <= 2:
            draw_ball(frame, trail[["ball_x", "ball_y", "ball_size"]].to_numpy())
        crop = frame[box[1]:box[3], box[0]:box[2]]
        panels[index] = cv2.resize(crop, PANEL, interpolation=cv2.INTER_AREA)
    return rows[["frame", "t_ms"]], panels

def demo_frames(shots, clips):
    out = []
    for dt, phase in timeline(-shots["knee_to_release_ms"].mean()):
        row = []
        for shot, (times, panels) in zip(shots.itertuples(), clips):
            if phase == "knee" and not np.isnan(shot.knee_to_release_ms):
                t_ms, active = shot.release_ms - shot.knee_to_release_ms, ["knee"]
            else:
                t_ms = shot.release_ms + dt
                active = tags(t_ms, shot.release_ms)
            frame = int(nearest_row(times, t_ms)["frame"])
            row.append(panel_overlay(panels[frame], shot, active, phase == "end"))
        gap = np.full((PANEL[1], GAP, 3), BACKGROUND, dtype=np.uint8)
        out.append(np.hstack([row[0], gap, row[1]]))
    return out

def shared_palette(frames, colours=128, samples=24):
    step = max(1, len(frames) // samples)
    return Image.fromarray(np.vstack(frames[::step])).quantize(colours, method=Image.Quantize.MEDIANCUT)

def save_gif(frames, path, frame_ms=FRAME_MS, colours=128):
    palette = shared_palette(frames, colours)
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=frame_ms, loop=0)

def plot_poses(poses, out, theme):
    import matplotlib.pyplot as plt
    from swish_or_brick.figures import NAMES as FIG_NAMES, save, style

    c = style(theme)
    chain = [POSE_NAMES.index(n) for n in ["right_index", "right_wrist", "right_elbow", "right_shoulder",
                                           "right_hip", "right_knee", "right_ankle", "right_foot_index"]]
    every = np.vstack(list(poses.values()))
    low, high = np.nanmin(every, axis=0) - 0.35, np.nanmax(every, axis=0) + 0.35
    fig, axes = plt.subplots(1, 2, figsize=(8, 5.6))
    for ax, (moment, title) in zip(axes, [("knee", "At the deepest knee bend"), ("release", "At release")]):
        for shooter in ["mehmet", "father"]:
            pose = poses[(shooter, moment)]
            ax.plot(pose[chain, 0], pose[chain, 1], color=c[shooter], linewidth=4, solid_capstyle="round",
                    marker="o", markersize=6, markeredgecolor=c["surface"], label=FIG_NAMES[shooter])
            ax.scatter(*pose[POSE_NAMES.index("nose")], s=380, color=c[shooter], alpha=0.35, edgecolor="none")
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=11, loc="center", color=c["muted"], fontweight="normal")
    fig.text(0.02, 1.02, "Two shooting styles, median pose of every shot", fontsize=13, fontweight="semibold",
             color=c["text"])
    fig.text(0.02, 0.975, "Right side as the camera sees it, basket to the right; scaled by torso length",
             fontsize=10, color=c["muted"])
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.02), ncol=2, fontsize=10)
    save(fig, out, "poses", theme)

if __name__ == "__main__":
    from swish_or_brick.ball_all import part_path
    from swish_or_brick.config import ROOT, SESSIONS_PATH, TABLE_PATH, VIDEO_DIR
    from swish_or_brick.extract import landmarks_path
    from swish_or_brick.roi import get_roi
    from swish_or_brick.video import find_video

    mode = sys.argv[1] if len(sys.argv) > 1 else "gif"
    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    sessions = pd.read_csv(SESSIONS_PATH)
    table = pd.read_csv(TABLE_PATH)
    table["start_frame"] = table["shot_id"].str.split(":").str[1].astype(int)

    if mode == "pose":
        landmarks = {v: pd.read_parquet(landmarks_path(v), columns=POSE_COLUMNS) for v in table["video_file"].unique()}
        poses = shooter_poses(table, landmarks)
        for theme in ["light", "dark"]:
            plot_poses(poses, out, theme)
        print("saved poses-light.png and poses-dark.png")
        sys.exit()

    balls = pd.concat([pd.read_parquet(part_path(v)) for v in table["video_file"].unique()])
    fps = sessions.groupby("session_id")["fps"].first()
    shots = pick_demo_shots(table, fps, ball_after_release(balls, table))
    print(shots[["shot_id", "shooter", "session_id", "elbow", "knee_bend"]].to_string(index=False))
    clips = []
    for shot in shots.itertuples():
        landmarks = pd.read_parquet(landmarks_path(shot.video_file))
        ball = balls[(balls["video_file"] == shot.video_file) & (balls["start_frame"] == shot.start_frame)]
        clips.append(shot_panels(shot, find_video(shot.video_file, VIDEO_DIR), landmarks,
                                 ball.sort_values("frame"), get_roi(shot.video_file)))
    frames = demo_frames(shots, clips)
    if mode == "still":
        release = next(i for i, (_, phase) in enumerate(timeline(-shots["knee_to_release_ms"].mean()))
                       if phase == "release")
        Image.fromarray(frames[release]).save(out / "demo_still.png")
        print("saved demo_still.png")
        sys.exit()
    save_gif(frames, out / "demo.gif")
    size_mb = (out / "demo.gif").stat().st_size / 1e6
    print(f"saved demo.gif: {len(frames)} frames, {size_mb:.1f} MB")