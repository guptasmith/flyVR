#!/usr/bin/env python3
"""
Collect radial displacement data from all flies in behavioral_data/,
compute run-based radial displacement for each trial, and generate a single
violin plot grouped by odor (ACV, AIR, BEN), with first vs second trial
colored differently.

Assumed structure:

matrixStatic/
  behavioral_data/
    fly362/
      trial1.csv
      trial1_bg.csv
      trial2.csv
      ...
    fly364/
      ...
    ...
    Data_recordings.xlsx
  analysis/
    all_flies_radial_displacement.py  <-- this script
"""

from pathlib import Path
import numpy as np
import pandas as pd
from plotnine import (
    ggplot, aes, geom_violin, geom_jitter,
    theme_bw, labs
)

# ------------- CONSTANTS / CONFIG -------------

CX, CY = 500.0, 500.0  # arena center (mm)

CENTER_THRESH = 15.0   # "near center" radius to detect center reset (mm)
OUTER_HIGH = 490.0     # large radius to detect outer reset (mm)
MIDDLE_LOW = 200.0     # radius after reset should be > this
MIDDLE_HIGH = 400.0    # radius after reset should be < this

# Odor order on x-axis
ODOR_ORDER = ["ACV", "AIR", "BEN"]

# ------------------------------------------------

def segment_runs_by_resets(df,
                           cx=CX,
                           cy=CY,
                           center_thresh=CENTER_THRESH,
                           outer_high=OUTER_HIGH,
                           middle_low=MIDDLE_LOW,
                           middle_high=MIDDLE_HIGH):
    """
    Segment a trial into runs using reset events at center and outer.

    A "center reset" is detected when:
        r < center_thresh and next r > middle_low
    An "outer reset" when:
        r > outer_high and next r < middle_high

    Returns:
        r: numpy array of radii (mm)
        runs: list of dicts with keys:
            'start' (index), 'end' (index),
            'type' ('center'/'outer'/'residual')
    """
    x = df["x"].values
    y = df["y"].values
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    n = len(r)

    center_idxs = np.where(
        (r < center_thresh) &
        (np.roll(r, -1) > middle_low)
    )[0]

    outer_idxs = np.where(
        (r > outer_high) &
        (np.roll(r, -1) < middle_high)
    )[0]

    events = []
    for idx in center_idxs:
        if idx < n - 1:
            events.append({"idx": int(idx), "type": "center"})
    for idx in outer_idxs:
        if idx < n - 1:
            events.append({"idx": int(idx), "type": "outer"})
    events = sorted(events, key=lambda d: d["idx"])

    runs = []
    start_idx = 0

    for ev in events:
        end_idx = ev["idx"]
        if end_idx <= start_idx:
            continue
        runs.append({
            "start": int(start_idx),
            "end": int(end_idx),
            "type": ev["type"],
        })
        start_idx = end_idx + 1

    # residual run
    if start_idx < n - 1:
        runs.append({
            "start": int(start_idx),
            "end": int(n - 1),
            "type": "residual",
        })

    return r, runs

def compute_displacement_from_r(r, runs):
    """
    Given radii r and list of runs, compute total radial displacement.

    For each run:
        disp_run = r_start - r_end

    Positive = net movement toward center,
    Negative = net movement toward outer.

    Returns:
        total_disp_mm: float
        runs_with_info: runs with r_start, r_end, disp per run
    """
    total = 0.0
    runs_info = []
    for run in runs:
        rs = float(r[run["start"]])
        re = float(r[run["end"]])
        disp = rs - re
        info = dict(run)
        info["r_start"] = rs
        info["r_end"] = re
        info["disp_mm"] = disp
        runs_info.append(info)
        total += disp
    return total, runs_info

def compute_total_displacement_for_trial(df):
    """
    Convenience wrapper: segment a trial and compute total radial displacement.
    """
    r, runs = segment_runs_by_resets(df)
    total_disp, _ = compute_displacement_from_r(r, runs)
    return total_disp

def map_raw_odor_to_simple(label: str) -> str:
    """
    Map raw odor labels from Data_recordings.xlsx to simple labels: ACV, AIR, BEN.

    Assumptions (change if needed):
        - contains 'ACV' -> 'ACV'
        - contains 'MO' or 'PARA' or 'AIR' -> 'AIR'
        - contains 'BEN' -> 'BEN'
        - otherwise return original string
    """
    l = label.upper()
    if "ACV" in l:
        return "ACV"
    if "MO" in l or "PARA" in l or "AIR" in l:
        return "AIR"
    if "BEN" in l:
        return "BEN"
    return label

def main():
    # Assume script in matrixStatic/analysis
    analysis_dir = Path(__file__).resolve().parent
    root_dir = analysis_dir.parent
    behav_dir = root_dir / "behavioral_data"

    data_rec_path = behav_dir / "Data_recordings.xlsx"
    data_rec = pd.read_excel(data_rec_path)

    # Find all fly directories: behavioral_data/flyXXX
    fly_dirs = sorted(
        d for d in behav_dir.iterdir()
        if d.is_dir() and d.name.startswith("fly")
    )

    all_rows = []

    for fly_dir in fly_dirs:
        fly_name = fly_dir.name  # e.g., 'fly362'
        try:
            fly_id = int(fly_name.replace("fly", ""))
        except ValueError:
            print(f"Skipping non-standard directory {fly_name}")
            continue

        # Match this fly in Data_recordings
        row = data_rec.loc[data_rec["Individual ID"] == fly_id]
        if row.empty:
            print(f"?? No entry for fly {fly_id} in Data_recordings.xlsx - skipping.")
            continue

        row = row.iloc[0]
        odor_order_str = str(row["Odor order"])
        odor_list_raw = [o.strip() for o in odor_order_str.split(",")]

        # Map raw odor codes to simple names ACV/AIR/BEN
        odor_list_simple = [map_raw_odor_to_simple(o) for o in odor_list_raw]

        # Collect trials for this fly, skipping *_bg.csv
        trial_paths = sorted(
            [p for p in fly_dir.glob("trial*.csv") if "_bg" not in p.name]
        )
        if len(trial_paths) == 0:
            print(f"?? No trial csv found for {fly_name} - skipping.")
            continue

        print(f"Processing {fly_name} with {len(trial_paths)} trials.")

        for i, path in enumerate(trial_paths):
            trial_num = i + 1  # assume order: trial1, trial2, ...

            if trial_num > len(odor_list_simple):
                print(f"  ?? trial{trial_num} has no odor entry; marking odor='NA'")
                odor_simple = "NA"
            else:
                odor_simple = odor_list_simple[trial_num - 1]

            df = pd.read_csv(path)

            total_disp = compute_total_displacement_for_trial(df)

            all_rows.append({
                "fly_id": fly_id,
                "fly_dir": fly_name,
                "trial_num": trial_num,
                "trial_file": path.name,
                "odor_simple": odor_simple,
                "displacement_mm": total_disp
            })

    if not all_rows:
        print("No data collected from any fly. Exiting.")
        return

    disp_df = pd.DataFrame(all_rows)

    # Keep only odors we know about for the final violin
    disp_df = disp_df[disp_df["odor_simple"].isin(ODOR_ORDER)].copy()

    # Preserve explicit odor order ACV, AIR, BEN
    disp_df["odor_simple"] = pd.Categorical(
        disp_df["odor_simple"],
        categories=ODOR_ORDER,
        ordered=True
    )

    # Sort to get consistent trial ordering inside each odor per fly
    disp_df = disp_df.sort_values(["fly_id", "odor_simple", "trial_num"]).reset_index(drop=True)

    # Label first vs second trial within each odor for each fly
    disp_df["trial_index_within_odor"] = (
        disp_df.groupby(["fly_id", "odor_simple"]).cumcount() + 1
    )

    # Map 1 -> first, 2 -> second, >2 -> 'other'
    disp_df["trial_index_within_odor"] = disp_df["trial_index_within_odor"].map(
        lambda n: "first" if n == 1 else ("second" if n == 2 else f"{n}"))
    
    print("Combined displacement dataframe (head):")
    print(disp_df.head())

    # Make a single violin plot combining all flies
    p = (
        ggplot(disp_df, aes(x="odor_simple", y="displacement_mm"))
        + geom_violin()
        + geom_jitter(
            aes(color="trial_index_within_odor"),
            width=0.1, height=0, size=2
        )
        + theme_bw()
        + labs(
            title="All flies: radial displacement per odor",
            x="Odor",
            y="Total radial displacement per trial (mm)",
            color="Trial index within odor"
        )
    )

    # Save plot in analysis/ directory
    out_path = analysis_dir / "all_flies_radial_displacement_violin.png"
    p.save(out_path, dpi=300)
    print(f"\nSaved combined violin plot to {out_path}")

    # Optional: also save the data
    data_out = analysis_dir / "all_flies_radial_displacement.csv"
    disp_df.to_csv(data_out, index=False)
    print(f"Saved combined displacement data to {data_out}")

if __name__ == "__main__":
    main()
