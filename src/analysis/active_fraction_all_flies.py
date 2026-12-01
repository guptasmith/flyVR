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

FPS = 5
DT = 1.0 / FPS

RESET_SPEED = 100.0
INACTIVE_SPEED = 1.0
INACTIVE_FRAMES = int(2 * FPS)

ODOR_ORDER = ["ACV", "AIR", "BEN"]

BASE = Path("../behavioral_data")
RECORDINGS_XLSX = BASE / "Data_recordings.xlsx"

# ---------------- HELPERS ----------------

def compute_speed(df):
    dx = df["x"].diff()
    dy = df["y"].diff()
    speed = np.sqrt(dx*dx + dy*dy) / DT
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

        df["speed"] = compute_speed(df)
        df = df[df["speed"] <= RESET_SPEED].copy()
        df.reset_index(drop=True, inplace=True)

        df["inactive"] = detect_inactive(df["speed"])
        active_fraction = 1.0 - df["inactive"].mean()

        rows.append({
            "fly": fly,
            "trial": trial_idx,
            "odor": odor,
            "active_fraction": active_fraction
        })

data = pd.DataFrame(rows)
data["odor"] = pd.Categorical(data["odor"], ODOR_ORDER, ordered=True)

p = (
    ggplot(data, aes(x="odor", y="active_fraction"))
    + geom_violin()
    + geom_jitter(width=0.1, height=0, size=2)
    + theme_bw()
    + labs(
        title="Active fraction per trial (all flies)",
        x="Odor",
        y="Active fraction"
    )
)

out = Path(__file__).parent / "figs/violin_active_fraction_all_flies.png"
p.save(out, dpi=300)
print("Saved:", out)
