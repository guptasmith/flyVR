# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from pathlib import Path
from plotnine import (
    ggplot, aes, geom_violin, geom_jitter,
    theme_bw, labs, theme, element_text
)

############################################################
# CONFIGURATION
############################################################

BASE = Path("../behavioral_data")
META_FILE = BASE / "Data_recordings.xlsx"

SPEED_THRESH = 5.0      # speed threshold in mm/s
RESET_SPEED = 100.0     # remove reset frames with speed > 100 mm/s
FPS = 5                 # sampling rate in Hz

############################################################
# SCORING SYSTEM (DIAGONAL)
############################################################

def diagonal_score(v):
    """
    Diagonal scoring:
    valves 1,2,8 -> +1
    valves 4,5,6 -> -1
    valves 3,7   -> 0
    """
    if v in [1, 2, 8]:
        return 1
    if v in [4, 5, 6]:
        return -1
    if v in [3, 7]:
        return 0
    return 0

############################################################
# SPEED COMPUTATION
############################################################

def compute_speed(df):
    dt = 1.0 / FPS
    dx = df["x"].diff()
    dy = df["y"].diff()
    dist = np.sqrt(dx * dx + dy * dy)
    speed = dist / dt
    speed.iloc[0] = 0.0
    return speed

############################################################
# PROCESS A SINGLE TRIAL
############################################################

def process_trial(csv_path):
    df = pd.read_csv(csv_path)

    df["speed"] = compute_speed(df)

    # remove resets
    df = df[df["speed"] <= RESET_SPEED].copy()

    # compute diagonal scores
    df["score"] = df["valveNum"].apply(diagonal_score)

    # apply speed threshold (exclude slow frames)
    df_valid = df[df["speed"] >= SPEED_THRESH]

    if len(df_valid) == 0:
        return np.nan

    return df_valid["score"].mean()

############################################################
# PROCESS A SINGLE FLY
############################################################

def process_fly(fly_dir, meta):
    fly_id = int(fly_dir.name.replace("fly", ""))

    # find metadata row
    row = meta[meta["Individual ID"] == fly_id]
    if row.empty:
        print("WARNING: No metadata entry for fly", fly_id)
        return pd.DataFrame()

    # parse odor order string into a 6-element list
    odor_list = row["Odor order"].values[0].split(",")

    results = []

    # loop through trial1.csv ... trial6.csv
    for i in range(1, 7):
        csv_path = fly_dir / f"trial{i}.csv"
        if not csv_path.exists():
            continue

        odor_raw = odor_list[i - 1]

        # simplify odor labels: ACV100% -> ACV, etc.
        if "ACV" in odor_raw:
            odor = "ACV"
        elif "AIR" in odor_raw:
            odor = "AIR"
        elif "BEN" in odor_raw:
            odor = "BEN"
        else:
            odor = odor_raw

        pi = process_trial(csv_path)
        # Print per-trial preference index
        print(f"    Fly {fly_id}  Trial {i}  Odor {odor}  PI = {pi:.4f}")

        results.append({
            "fly_id": fly_id,
            "trial": i,
            "odor": odor,
            "preference_index": pi
        })

    return pd.DataFrame(results)

############################################################
# MAIN
############################################################

def main():
    # load metadata
    meta = pd.read_excel(META_FILE)

    # list fly directories
    fly_dirs = sorted([d for d in BASE.iterdir()
                       if d.is_dir() and d.name.startswith("fly")])

    all_results = []

    for fly_dir in fly_dirs:
        print("Processing", fly_dir.name, "...")
        df_fly = process_fly(fly_dir, meta)
        if len(df_fly) > 0:
            all_results.append(df_fly)

    # combine all flies
    df_all = pd.concat(all_results, ignore_index=True)
    print("Total trials processed:", len(df_all))

    ############################################################
    # PLOT: ONE VIOLIN FOR ALL FLIES
    ############################################################

    plot = (
        ggplot(df_all, aes(x="odor", y="preference_index")) +
        geom_violin(fill="#cce5ff", alpha=0.8) +
        geom_jitter(width=0.1, height=0, alpha=0.6, color="black") +
        theme_bw() +
        labs(
            title="Combined Preference Index (All Flies)\nDiagonal Scoring, Speed >= 5 mm/s",
            x="Odor",
            y="Preference Index"
        ) +
        theme(
            axis_title=element_text(size=12),
            axis_text=element_text(size=10),
            plot_title=element_text(size=14, weight="bold")
        )
    )

    out_file = Path("combined_preference_index_violin.png")
    plot.save(filename=str(out_file), dpi=300)

    print("Saved combined violin plot ->", out_file)

if __name__ == "__main__":
    main()
