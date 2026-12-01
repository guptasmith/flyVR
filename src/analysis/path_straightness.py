# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from pathlib import Path

# =========================
# Parameters (LOCKED)
# =========================
CENTER = np.array([500.0, 500.0])
START_RADIUS = 250.0          # informational only
JUMP_THRESH = 80.0            # teleport threshold (pixels ÷ mm)

# =========================
# User-set variables
# =========================
fly = "fly390"
trial = 1                    # integer, e.g. 1  trial1.csv

# =========================
# Paths
# =========================
ROOT = Path(__file__).resolve().parents[1]   # project root
DATA_DIR = ROOT / "behavioral_data" / fly
CSV_FILE = DATA_DIR / f"trial{trial}.csv"

# =========================
# Load data
# =========================
df = pd.read_csv(CSV_FILE)

# Assumes x, y are columns 3 and 4 (0-indexed)
x = df.iloc[:, 3].to_numpy()
y = df.iloc[:, 4].to_numpy()

# =========================
# Detect teleports
# =========================
dx = np.diff(x)
dy = np.diff(y)

jump_inds = np.where(
    (np.abs(dx) > JUMP_THRESH) | (np.abs(dy) > JUMP_THRESH)
)[0]

# Run start/end indices
run_starts = [0] + (jump_inds + 1).tolist()
run_ends   = jump_inds.tolist() + [len(x) - 1]

# =========================
# Compute run-wise metrics
# =========================
results = []

for run_id, (i0, i1) in enumerate(zip(run_starts, run_ends), start=1):

    xr = x[i0:i1 + 1]
    yr = y[i0:i1 + 1]

    # Distance (teleport-safe)
    dxr = np.diff(xr)
    dyr = np.diff(yr)
    distance = np.sum(np.sqrt(dxr**2 + dyr**2))

    # Radii
    r_start = np.linalg.norm(np.array([xr[0], yr[0]]) - CENTER)
    r_end   = np.linalg.norm(np.array([xr[-1], yr[-1]]) - CENTER)

    displacement = r_start - r_end

    straightness = displacement / distance if distance > 0 else np.nan

    results.append({
        "fly": fly,
        "trial": trial,
        "run": run_id,
        "r_start": r_start,
        "r_end": r_end,
        "displacement": displacement,
        "distance": distance,
        "straightness": straightness
    })

# =========================
# Output
# =========================
results_df = pd.DataFrame(results)

print(results_df.to_string(
    index=False,
    formatters={
        "r_start": "{:.2f}".format,
        "r_end": "{:.2f}".format,
        "displacement": "{:.3f}".format,
        "distance": "{:.3f}".format,
        "straightness": "{:.3f}".format,
    }
))

# =========================
# Preference Index (PI)
# =========================
total_displacement = results_df["displacement"].sum()
total_distance = results_df["distance"].sum()

PI = total_displacement / total_distance if total_distance > 0 else np.nan
print("\nPreference Index (sum displacement / sum distance):")
print(f"PI = {PI:.4f}")
