#!/usr/bin/env python3

"""
Combine stitched trajectories by odor across all flies.

Edit TEST_FLIES to restrict analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

CENTER = np.array([500.0, 500.0])
RESET_JUMP = 80.0

# ===== DEBUG SWITCH =====
TEST_FLIES = None
# Example:
# TEST_FLIES = {"fly362", "fly364"}

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "behavioral_data"
OUTPUT_DIR = ROOT / "analysis" / "odor_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Locate Excel automatically
# ============================================================

excel_candidates = [
    DATA_DIR / "Data_recordings.xlsx",
    ROOT / "analysis" / "Data_recordings.xlsx",
    ROOT / "Data_recordings" / "Data_recordings.xlsx",
]

EXCEL_FILE = next((p for p in excel_candidates if p.exists()), None)
if EXCEL_FILE is None:
    raise FileNotFoundError("Could not locate Data_recordings.xlsx")

print("Using Excel:", EXCEL_FILE)
print("Testing flies:", TEST_FLIES or "ALL")

# ============================================================
# Helpers
# ============================================================

def normalize_fly(x):
    return f"fly{str(x).lower().replace('fly','').strip()}"

def parse_trial(x):
    return int(str(x).lower().replace("trial", "").strip())

def normalize_odor(x):
    x = str(x).lower()
    if "acv" in x: return "ACV"
    if "air" in x: return "AIR"
    if "ben" in x: return "BEN"
    return None

# ============================================================
# Load Excel mapping
# ============================================================

rec = pd.read_excel(EXCEL_FILE, sheet_name="Recordings")
rec.columns = rec.columns.str.lower().str.strip()

trial_to_odor = {}
for _, row in rec.iterrows():
    try:
        fly = normalize_fly(row["individual id"])
        trial = parse_trial(row["trial number"])
        trial_to_odor[(fly, trial)] = row["odor"]
    except:
        continue

print("Loaded mappings:", len(trial_to_odor))

# ============================================================
# Stitching function
# ============================================================

def stitched_local_axes(csv_path):
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    if data.size == 0:
        return None

    arena_y = data[:, 4].astype(float)  # vertical
    arena_x = data[:, 3].astype(float)  # horizontal

    dx = np.diff(arena_x)
    dy = np.diff(arena_y)
    jumps = np.where((np.abs(dx) > RESET_JUMP) | (np.abs(dy) > RESET_JUMP))[0]

    split_idx = np.concatenate(([0], jumps + 1, [len(arena_x)]))
    runs = [(split_idx[i], split_idx[i + 1]) for i in range(len(split_idx) - 1)]

    pos = np.array([0.0, 0.0])
    stitched = []

    for s, e in runs:
        if e - s < 2:
            continue

        pts = np.column_stack([arena_x[s:e], arena_y[s:e]])

        for i in range(1, len(pts)):
            delta = pts[i] - pts[i - 1]

            r_vec = CENTER - pts[i]
            r_norm = np.linalg.norm(r_vec)
            if r_norm < 1e-6:
                continue

            r_hat = r_vec / r_norm
            t_hat = np.array([-r_hat[1], r_hat[0]])

            pos += np.array([
                np.dot(delta, t_hat),   # x = perp
                np.dot(delta, r_hat)    # y = radial
            ])
            stitched.append(pos.copy())

    return np.vstack(stitched) if stitched else None

# ============================================================
# Collect trajectories
# ============================================================

odor_trajs = {"ACV": [], "AIR": [], "BEN": []}

for fly_dir in DATA_DIR.iterdir():
    if not fly_dir.is_dir():
        continue

    fly_id = fly_dir.name.lower()

    # TEST FILTER
    if TEST_FLIES and fly_id not in TEST_FLIES:
        continue

    print("Processing", fly_id)

    for csv_file in fly_dir.glob("trial*.csv"):
        if "_bg" in csv_file.name:
            continue

        try:
            trial_num = parse_trial(csv_file.stem)
        except:
            continue

        key = (fly_id, trial_num)
        if key not in trial_to_odor:
            continue

        odor = normalize_odor(trial_to_odor[key])
        if odor is None:
            continue

        traj = stitched_local_axes(csv_file)
        if traj is not None:
            odor_trajs[odor].append(traj)

# ============================================================
# Plot
# ============================================================

# ============================================================
# PUBLICATION-GRADE PLOT
# ============================================================
# ============================================================
# PUBLICATION-GRADE PLOT (Ensure this has NO indentation!)
# ============================================================

# 1. Determine global axis limits to ensure visual parity across panels
all_x, all_y = [], []
for trajs in odor_trajs.values():
    for traj in trajs:
        all_x.extend(traj[:, 0])
        all_y.extend(traj[:, 1])

if not all_x:
    print("No trajectories found to plot.")
else:
    # Add a 5% buffer to the global limits
    margin_x = (np.max(all_x) - np.min(all_x)) * 0.05
    margin_y = (np.max(all_y) - np.min(all_y)) * 0.05
    global_xlim = (np.min(all_x) - margin_x, np.max(all_x) + margin_x)
    global_ylim = (np.min(all_y) - margin_y, np.max(all_y) + margin_y)

    # --- WHITE SPACE FIX: Calculate perfect figure dimensions ---
    data_width = global_xlim[1] - global_xlim[0]
    data_height = global_ylim[1] - global_ylim[0]
    
    # 3 columns wide, 1 row tall
    target_ratio = (data_width * 3) / data_height
    
    # Lock the height to 6 inches, dynamically scale the width
    base_height = 6.0
    ideal_width = base_height * target_ratio

    plot_order = ["ACV", "AIR", "BEN"]
    
    # Create the 1x3 grid using the computed ideal size
    fig, axes = plt.subplots(1, 3, figsize=(ideal_width, base_height), sharex=True, sharey=True)
    
    for i, odor in enumerate(plot_order):
        ax = axes[i]
        trajs = odor_trajs.get(odor, [])
        
        for traj in trajs:
            # --- VISIBILITY FIX: Increased alpha and linewidth ---
            ax.plot(traj[:, 0], traj[:, 1], alpha=0.6, linewidth=1.5)

        # Plot the origin starting point
        ax.scatter([0], [0], color="black", s=40, zorder=5, marker='x') 
        
        # Enforce exact physical dimensions and global limits
        ax.set_aspect("equal")
        ax.set_xlim(global_xlim)
        ax.set_ylim(global_ylim)
        ax.axis("off") 
        
        # Keep raw titles
        ax.set_title(odor, fontsize=18, fontweight='bold', pad=10)

    # Pull the subplots flush against each other
    plt.subplots_adjust(wspace=0.05, left=0.02, right=0.98, top=0.9, bottom=0.02)
    
    # Save as both high-res PNG and PDF with tight exterior padding
    out_png = OUTPUT_DIR / "Combined_Odor_Trajectories.png"
    out_pdf = OUTPUT_DIR / "Combined_Odor_Trajectories.pdf"
    
    plt.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.1)
    plt.savefig(out_pdf, dpi=600, bbox_inches="tight", format='pdf', pad_inches=0.1)
    
    print(f"\nPublication plots successfully saved to: {OUTPUT_DIR}")
