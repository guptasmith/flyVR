#!/usr/bin/env python3
"""
Compute run-based radial displacement for fly 362 and
plot a violin grouped by odor using plotnine.

Assumed structure (from matrixStatic root):

matrixStatic/
  behavioral_data/
    fly362/
      trial1.csv
      trial2.csv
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

FLY_ID = 396
CX, CY = 500.0, 500.0  # arena center (mm)
CENTER_THRESH = 15.0   # radius threshold to detect center reset (mm)
OUTER_HIGH = 490.0     # radius threshold to detect outer reset (mm)
MIDDLE_LOW = 200.0     # radius range after reset (to middle circle)
MIDDLE_HIGH = 400.0

# -----------------------------------------

def compute_runs_displacement(df, cx=CX, cy=CY):
    """
    Compute total radial displacement for one trial by:
    - segmenting trajectory into runs between resets
    - for each run, computing projection of (end-start) onto inward radial
      direction at the run start
    - adding a final residual run to the last frame

    Returns:
        total_disp_mm (float)
    """
    x = df["x"].values
    y = df["y"].values
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    n = len(r)

    # Detect center resets: small r then next frame jumps to middle (~250)
    center_idxs = np.where(
        (r < CENTER_THRESH) &
        (np.roll(r, -1) > MIDDLE_LOW)
    )[0]

    # Detect outer resets: large r then next frame jumps back toward middle
    outer_idxs = np.where(
        (r > OUTER_HIGH) &
        (np.roll(r, -1) < MIDDLE_HIGH)
    )[0]

    events = []
    for idx in center_idxs:
        if idx < n - 1:
            events.append({"idx": int(idx), "type": "center"})
    for idx in outer_idxs:
        if idx < n - 1:
            events.append({"idx": int(idx), "type": "outer"})
    events = sorted(events, key=lambda d: d["idx"])

    total_disp = 0.0
    start_idx = 0

    # Helper to compute projection for a single run
    def run_projection(s, e):
        xs, ys = x[s], y[s]
        xe, ye = x[e], y[e]
        # inward radial unit vector at start
        vx_in = cx - xs
        vy_in = cy - ys
        norm = np.hypot(vx_in, vy_in)
        if norm == 0:
            return 0.0
        ux_in = vx_in / norm
        uy_in = vy_in / norm
        dx = xe - xs
        dy = ye - ys
        # positive = toward center
        return dx * ux_in + dy * uy_in

    # Runs ending in resets
    for ev in events:
        end_idx = ev["idx"]
        if end_idx <= start_idx:
            continue
        total_disp += run_projection(start_idx, end_idx)
        start_idx = end_idx + 1

    # Residual run from last reset to end of trial
    if start_idx < n - 1:
        total_disp += run_projection(start_idx, n - 1)

    return total_disp

def main():
    # Assume this script is in matrixStatic/analysis
    analysis_dir = Path(__file__).resolve().parent
    root_dir = analysis_dir.parent
    behav_dir = root_dir / "behavioral_data"

    # ---------- Load odor info for fly 362 ----------
    data_rec_path = behav_dir / "Data_recordings.xlsx"
    data_rec = pd.read_excel(data_rec_path)
    row = data_rec.loc[data_rec["Individual ID"] == FLY_ID].iloc[0]
    odor_order_str = str(row["Odor order"])
    odor_list = [o.strip() for o in odor_order_str.split(",")]

    # ---------- Load trials for this fly ----------
    fly_dir = behav_dir / f"fly{FLY_ID}"
    trial_paths = sorted([p for p in fly_dir.glob("trial*.csv") if "_bg" not in p.name])

    rows = []
    for i, path in enumerate(trial_paths):
        trial_num = i + 1  # assuming trial1.csv ... in odor order
        df = pd.read_csv(path)

        # Compute total radial displacement for this trial
        total_disp = compute_runs_displacement(df)

        rows.append({
            "fly_id": FLY_ID,
            "trial_num": trial_num,
            "trial_file": path.name,
            "odor": odor_list[trial_num - 1] if trial_num <= len(odor_list) else "NA",
            "displacement_mm": total_disp
        })

    disp_df = pd.DataFrame(rows)

    # ---------- Violin plot by odor ----------
    p = (
        ggplot(disp_df, aes(x="odor", y="displacement_mm"))
        + geom_violin()
        + geom_jitter(width=0.1, height=0, alpha=0.8)
        + theme_bw()
        + labs(
            title=f"Fly {FLY_ID}: radial displacement per trial",
            x="Odor",
            y="Total radial displacement per trial (mm)\n(sum of run-wise radial projections)"
        )
    )

    print(disp_df)
    print(p)
    # Optionally save:
    p.save(analysis_dir / f"fly{FLY_ID}_radial_displacement_violin.png", dpi=300)

if __name__ == "__main__":
    main()
