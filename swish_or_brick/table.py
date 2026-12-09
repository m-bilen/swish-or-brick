import pandas as pd

from swish_or_brick.features import FEATURES

OUTCOME = {"made": 1, "missed": 0}
COLUMNS = ["shot_id", "session_id", "shooter", "video_file", "start_ms", "release_ms",
           "shot_number", "label", "made"] + FEATURES

def labeled(shots, labels):
    table = shots.merge(labels[["shot_id", "label"]], on="shot_id", how="left", validate="one_to_one")
    if table["label"].isna().any():
        raise ValueError("Some shots have no label")
    return table

def real_shots(table):
    return table[table["label"] != "not_a_shot"]

def add_shot_number(table):
    table = table.sort_values(["session_id", "shooter", "video_file", "start_ms"])
    number = table.groupby(["session_id", "shooter"]).cumcount() + 1
    return table.assign(shot_number=number).reset_index(drop=True)

def build_table(shots, labels, features):
    table = add_shot_number(real_shots(labeled(shots, labels)))
    table = table.assign(made=table["label"].map(OUTCOME))
    table = table.merge(features, on="shot_id", how="left", validate="one_to_one")
    return table[COLUMNS]

if __name__ == "__main__":
    from swish_or_brick.config import FEATURES_PATH, MAKE_MISS_PATH, RELEASES_PATH, TABLE_PATH
    from swish_or_brick.labeler import read_labels, shots_to_label

    shots = shots_to_label(pd.read_csv(RELEASES_PATH))
    table = build_table(shots, read_labels(MAKE_MISS_PATH), pd.read_csv(FEATURES_PATH))
    table.to_csv(TABLE_PATH, index=False)
    summary = table.groupby(["session_id", "shooter"]).agg(shots=("shot_id", "size"), last_number=("shot_number", "max"))
    print(summary.to_string())
    print(f"{len(table)} real shots")