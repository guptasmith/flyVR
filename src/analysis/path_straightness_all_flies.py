#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
from plotnine import (
    ggplot, aes, geom_violin, geom_jitter,
    theme_bw, labs
)

# ---------------- CONFIG ----------------

CENTER = np.array([500.0, 500.0])
JUMP_THRESH = 80.0
ODOR_ORDER = ["ACV", "AIR", "BEN"]

BASE = Path("../behavioral_data")
RECORDINGS_XLSX = BASE / "Data_recordings.xlsx"

# ---------------- HELPERS ----------------

def compute_path_straightness(x, y):
    dx = np.diff(x)
    dy = np.diff(y)

    jump_inds = np.where(
        (np.abs(dx) > JUMP_THRESH) | (np.abs(dy) > JUMP_THRESH)
    )[0]

    run_starts = [0] + (jump_inds + 1).tolist()
    run_ends = jump_inds.tolist() + [len(x) - 1]

    total_disp = 0.0
    total_dist = 0.0

    for i0, i1 in zip(run_starts, run_ends):
        xr = x[i0:i1 + 1]
        yr = y[i0:i1 + 1]
        if len(xr) < 2:
            continue

        dxr = np.diff(xr)
        dyr = np.diff(yr)
        dist = np.sum(np.sqrt(dxr**2 + dyr**2))
        if dist == 0:
            continue

        r_start = np.linalg.norm([xr[0]-CENTER[0], yr[0]-CENTER[1]])
        r_end   = np.linalg.norm([xr[-1]-CENTER[0], yr[-1]-CENTER[1]])

        total_disp += (r_start - r_end)
        total_dist += dist

    return np.nan if total_dist == 0 else total_disp / total_dist

def simplify_odor(label):
    label = label.upper()
    if "ACV" in label:
        return "ACV"
    if "AIR" in label:
        return "AIR"
    if "BEN" in label:
        return "BEN"
    return None

# ---------------- MAIN ----------------

recordingData = pd.read_excel(RECORDINGS_XLSX)
rows = []

for _, rec in recordingData.iterrows():
    fly = f"fly{int(rec['Individual ID'])}"
    odor_sequence = [o.strip() for o in rec["Odor order"].split(",")]

    fly_dir = BASE / fly
    if not fly_dir.exists():
        continue

    for trial_idx, odor_raw in enumerate(odor_sequence, start=1):
        odor = simplify_odor(odor_raw)
        if odor not in ODOR_ORDER:
            continue

        csv_file = fly_dir / f"trial{trial_idx}.csv"
        if not csv_file.exists():
            continue

        df = pd.read_csv(csv_file)
        x = df.iloc[:, 3].to_numpy()
        y = df.iloc[:, 4].to_numpy()

        ps = compute_path_straightness(x, y)

        rows.append({
            "fly": fly,
            "trial": trial_idx,
            "odor": odor,
            "path_straightness": ps
        })

data = pd.DataFrame(rows)
data["odor"] = pd.Categorical(data["odor"], ODOR_ORDER, ordered=True)

p = (
    ggplot(data, aes(x="odor", y="path_straightness"))
    + geom_violin()
    + geom_jitter(width=0.1, height=0, size=2)
    + theme_bw()
    + labs(
        title="Path straightness per trial (all flies)",
        x="Odor",
        y="Path straightness"
    )
)

out = Path(__file__).parent / "figs/violin_path_straightness_all_flies.png"
p.save(out, dpi=300)
print("Saved:", out)
