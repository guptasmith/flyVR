# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from pathlib import Path

############################################################
# CONFIG (LOCKED)
############################################################

CENTER = np.array([500.0, 500.0])
JUMP_THRESH = 80.0          # teleport threshold (px ÷ mm)

FPS = 5
DT = 1.0 / FPS

RESET_SPEED = 100.0         # teleport artefact
INACTIVE_SPEED = 1.0        # mm/s
INACTIVE_FRAMES = int(2 * FPS)

BASE = Path("../behavioral_data")
RECORDINGS_XLSX = BASE / "Data_recordings.xlsx"

############################################################
# LOAD METADATA
############################################################

recordingData = pd.read_excel(RECORDINGS_XLSX, sheet_name="Recordings")

############################################################
# HELPERS
############################################################

def compute_speed(df):
    dx = df["x"].diff()
    dy = df["y"].diff()
    speed = np.sqrt(dx * dx + dy * dy) / DT
    speed.iloc[0] = 0.0
    return speed

def detect_inactive(speed):
    inactive_candidate = speed < INACTIVE_SPEED
    inactive = np.zeros(len(speed), dtype=bool)

    start = None
    for i, val in enumerate(inactive_candidate):
        if val and start is None:
            start = i
        if (not val or i == len(speed) - 1) and start is not None:
            end = i if not val else i + 1
            if end - start >= INACTIVE_FRAMES:
                inactive[start:end] = True
            start = None

    return inactive

def compute_path_PI(x, y):
    dx = np.diff(x)
    dy = np.diff(y)

    jump_inds = np.where(
        (np.abs(dx) > JUMP_THRESH) | (np.abs(dy) > JUMP_THRESH)
    )[0]

    run_starts = [0] + (jump_inds + 1).tolist()
    run_ends   = jump_inds.tolist() + [len(x) - 1]

    total_displacement = 0.0
    total_distance = 0.0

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

        r_start = np.linalg.norm([xr[0] - CENTER[0], yr[0] - CENTER[1]])
        r_end   = np.linalg.norm([xr[-1] - CENTER[0], yr[-1] - CENTER[1]])

        total_displacement += (r_start - r_end)
        total_distance += dist

    if total_distance == 0:
        return np.nan

    return total_displacement / total_distance

############################################################
# MAIN
############################################################

print("fly,trial,odor,path_PI,active_fraction,final_PI")

for fly_dir in sorted(BASE.glob("fly*")):
    if not fly_dir.is_dir():
        continue

    fly = fly_dir.name

    for csv_file in sorted(fly_dir.glob("trial*.csv")):

        # skip background trials
        if csv_file.stem.endswith("_bg"):
            continue

        # extract trial number
        trial = int("".join(filter(str.isdigit, csv_file.stem)))
        trial_str = f"trial{trial}"

        df = pd.read_csv(csv_file)

        # -----------------------------
        # Path PI
        # -----------------------------
        x = df.iloc[:, 3].to_numpy()
        y = df.iloc[:, 4].to_numpy()
        path_PI = compute_path_PI(x, y)

        # -----------------------------
        # Active fraction
        # -----------------------------
        df["speed"] = compute_speed(df)
        df = df[df["speed"] <= RESET_SPEED].copy()
        df.reset_index(drop=True, inplace=True)

        df["inactive"] = detect_inactive(df["speed"])
        active_fraction = 1.0 - df["inactive"].mean()

        # -----------------------------
        # Odor lookup
        # -----------------------------
        row = recordingData[
            (recordingData["Individual ID"] == fly) &
            (recordingData["Trial Number"] == trial_str)
        ]

        odor = "Unknown" if len(row) == 0 else row.iloc[0]["Odor"]

        # -----------------------------
        # Final PI
        # -----------------------------
        final_PI = path_PI * active_fraction

        print(
            f"{fly},{trial},{odor},"
            f"{path_PI:.4f},"
            f"{active_fraction:.4f},"
            f"{final_PI:.4f}"
        )
