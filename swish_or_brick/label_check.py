import pandas as pd

from swish_or_brick.labeler import shot_id
from swish_or_brick.release_eval import manual_shots

CHECK_A_FRAC = 0.10
CHECK_B_PER_SHOOTER = 50
SEED = 0

def shot_ids(df):
    return {shot_id(v, f) for v, f in zip(df["video_file"], df["start_frame"])}

def used_shot_ids(shots, train_plan, manual, reviewed, audit, blind):
    return (shot_ids(train_plan) | shot_ids(manual_shots(shots, manual))
            | shot_ids(reviewed) | shot_ids(audit) | shot_ids(blind))

def sample_check_a(shots, used, frac=CHECK_A_FRAC, seed=SEED):
    parts = []
    for _, group in shots.groupby(["session_id", "shooter"]):
        n = round(len(group) * frac)
        pool = group[~group["shot_id"].isin(used)]
        parts.append(pool.sample(n=n, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed)

def sample_check_b(shots, used, per_shooter=CHECK_B_PER_SHOOTER, seed=SEED):
    pool = shots[~shots["shot_id"].isin(used)]
    sample = pool.groupby("shooter").sample(n=per_shooter, random_state=seed)
    return sample.sample(frac=1, random_state=seed)


if __name__ == "__main__":
    from swish_or_brick.config import (AUDIT_PATH, BALL_TRAIN_PLAN_PATH, BLIND_CHECK_PATH, CHECK_A_SAMPLE_PATH,
                                       CHECK_B_SAMPLE_PATH, MANUAL_PATH, RELEASES_PATH, REVIEWED_PATH)
    from swish_or_brick.labeler import shots_to_label

    shots = shots_to_label(pd.read_csv(RELEASES_PATH))
    used = used_shot_ids(shots, pd.read_csv(BALL_TRAIN_PLAN_PATH), pd.read_csv(MANUAL_PATH),
                         pd.read_csv(REVIEWED_PATH), pd.read_csv(AUDIT_PATH), pd.read_csv(BLIND_CHECK_PATH))
    a = sample_check_a(shots, used)
    b = sample_check_b(shots, used | set(a["shot_id"]))
    a[["shot_id"]].to_csv(CHECK_A_SAMPLE_PATH, index=False)
    b[["shot_id"]].to_csv(CHECK_B_SAMPLE_PATH, index=False)
    print(f"used {len(used)}, check a {len(a)}, check b {len(b)}")