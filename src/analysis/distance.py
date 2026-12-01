#!/usr/bin/env python3
"""
Compute run-based radial displacement for fly 362 and
plot a violin grouped by odor using plotnine.

Assumed structure (from matrixStatic root):

matrixStatic/
  behavioral_data/
    fly362/
      trial1.csv
      trial1_bg.csv
      trial2.csv
      trial2_bg.csv
      ...
    Data_recordings.xlsx
  analysis/
    radial_displacement_fly362.py  <-- this script
"""

from pathlib import Path
import numpy as np
import pandas as pd
from plotnine import (
    ggplot, aes, geom_violin, geom_jitter,
    theme_bw, labs
)

# ----------------- CONFIG -----------------

CX, CY = 500.0, 500.0  # arena center (mm)

# thresholds for detecting resets
CENTER_THRESH = 15.0   # "near center" radius to consider a center reset (mm)
OUTER_HIGH = 490.0     # large radius to consider an outer reset (mm)
MIDDLE_LOW = 200.0     # r after reset should be > this (towards ~250)
MIDDLE_HIGH = 400.0    # r after reset should be < this (towards ~250)

# -----------------------------------------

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
            'start' (index), 'end' (index), 'type' ('center'/'outer'/'residual')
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

    # runs that end at resets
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

    # residual run to end of trial
    if start_idx < n - 1:
        runs.append({
            "start": int(start_idx),
            "end": int(n - 1),
            "type": "residual",
        })

    return r, runs

def compute_displacement_from_r(r, runs):
    """
    Given radii r and a list of runs, compute total radial displacement.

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

def main():

    # -------- choose flies here --------
    # flies_to_run = [362, 363, 364, 365, 366,368,370,374,375,376,377,380,381, 383,384]
    flies_to_run = [390, 396]
    # -----------------------------------

    analysis_dir = Path(__file__).resolve().parent
    root_dir = analysis_dir.parent
    behav_dir = root_dir / "behavioral_data"

    for FLY_ID in flies_to_run:
        print(f"\n=== Processing fly {FLY_ID} ===")

        # ---------- Load odor order for this fly ----------
        data_rec_path = behav_dir / "Data_recordings.xlsx"
        data_rec = pd.read_excel(data_rec_path)

        row = data_rec.loc[data_rec["Individual ID"] == FLY_ID]
        if row.empty:
            print(f"??  No entry for fly {FLY_ID} in Data_recordings.xlsx - skipping.")
            continue

        row = row.iloc[0]
        odor_order_str = str(row["Odor order"])
        odor_list = [o.strip() for o in odor_order_str.split(",")]

        # ---------- Load trials for this fly (skip *_bg.csv) ----------
        fly_dir = behav_dir / f"fly{FLY_ID}"
        if not fly_dir.exists():
            print(f"?? Fly directory {fly_dir} not found - skipping.")
            continue

        trial_paths = sorted(
            [p for p in fly_dir.glob("trial*.csv") if "_bg" not in p.name]
        )

        if len(trial_paths) == 0:
            print(f"?? No trial csv found for fly {FLY_ID} - skipping.")
            continue

        rows = []
        for i, path in enumerate(trial_paths):
            trial_num = i + 1
            df = pd.read_csv(path)

            total_disp = compute_total_displacement_for_trial(df)

            rows.append({
                "fly_id": FLY_ID,
                "trial_num": trial_num,
                "trial_file": path.name,
                "odor": odor_list[trial_num - 1] if trial_num <= len(odor_list) else "NA",
                "displacement_mm": total_disp
            })

        disp_df = pd.DataFrame(rows)

        # -------- preserve odor order (fix duplicates) --------
        unique_odors = list(dict.fromkeys(odor_list))
        disp_df["odor"] = pd.Categorical(
            disp_df["odor"], categories=unique_odors, ordered=True
        )

        # -------- first vs second trial coloring --------
        disp_df = disp_df.sort_values(["odor", "trial_num"]).reset_index(drop=True)
        disp_df["trial_index_within_odor"] = (
            disp_df.groupby("odor").cumcount() + 1
        ).map({1: "first", 2: "second"})

        print(disp_df)

        # -------- make plot --------
        p = (
            ggplot(disp_df, aes(x="odor", y="displacement_mm"))
            + geom_violin()
            + geom_jitter(
                aes(color="trial_index_within_odor"),
                width=0.1, height=0, size=3
            )
            + theme_bw()
            + labs(
                title=f"Fly {FLY_ID}: radial displacement",
                x="Odor",
                y="Total radial displacement (mm)",
                color="Trial index"
            )
        )

        # -------- save plot to fly directory --------
        out_path = fly_dir / "radial_displacement_violin.png"
        p.save(out_path, dpi=300)
        print(f"Saved plot for fly {FLY_ID}  {out_path}")

if __name__ == "__main__":
    main()
