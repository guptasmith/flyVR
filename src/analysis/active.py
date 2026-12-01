# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from pathlib import Path
from plotnine import (
    ggplot, aes, geom_line, geom_rect,
    geom_hline, theme_bw, labs, theme, element_text
)

############################################################
# CONFIG
############################################################

BASE = Path("../behavioral_data")

FLY_ID = 377
TRIAL_NUM = 2

CSV_PATH = BASE / f"fly{FLY_ID}" / f"trial{TRIAL_NUM}.csv"
OUT_FIG = Path(f"fly{FLY_ID}_trial{TRIAL_NUM}_speed_inactive.png")

FPS = 5
DT = 1.0 / FPS

RESET_SPEED = 100.0     # teleport threshold
INACTIVE_SPEED = 1.0    # mm/s
INACTIVE_FRAMES = int(2 * FPS)  # 2 seconds

############################################################
# LOAD + SPEED
############################################################

df = pd.read_csv(CSV_PATH)

dx = df["x"].diff()
dy = df["y"].diff()
speed = np.sqrt(dx * dx + dy * dy) / DT
speed.iloc[0] = 0.0
df["speed"] = speed

############################################################
# REMOVE TELEPORT FRAMES
############################################################

df = df[df["speed"] <= RESET_SPEED].copy()
df.reset_index(drop=True, inplace=True)

############################################################
# DETECT INACTIVE PERIODS
############################################################

inactive_candidate = df["speed"] < INACTIVE_SPEED
inactive = np.zeros(len(df), dtype=bool)

start = None
for i, val in enumerate(inactive_candidate):
    if val and start is None:
        start = i
    if (not val or i == len(inactive_candidate) - 1) and start is not None:
        end = i if not val else i + 1
        if end - start >= INACTIVE_FRAMES:
            inactive[start:end] = True
        start = None

df["inactive"] = inactive
df["time"] = np.arange(len(df)) / FPS

############################################################
# FRACTION OF ACTIVE PERIOD
############################################################

fraction_active = 1.0 - inactive.mean()
print(f"Fly {FLY_ID}, Trial {TRIAL_NUM}")
print(f"Fraction active = {fraction_active:.4f}")

############################################################
# BUILD INACTIVE RECTANGLES FOR PLOTNINE
############################################################

rects = []
idx = np.where(inactive)[0]

if len(idx) > 0:
    s = idx[0]
    for i in range(1, len(idx)):
        if idx[i] != idx[i - 1] + 1:
            rects.append((s, idx[i - 1]))
            s = idx[i]
    rects.append((s, idx[-1]))

rect_df = pd.DataFrame(rects, columns=["start", "end"])
rect_df["xmin"] = rect_df["start"] / FPS
rect_df["xmax"] = rect_df["end"] / FPS
rect_df["ymin"] = 0
rect_df["ymax"] = df["speed"].max()

############################################################
# PLOT
############################################################

p = (
    ggplot(df, aes(x="time", y="speed")) +
    geom_line(color="black") +
    geom_hline(yintercept=INACTIVE_SPEED, linetype="dashed", color="blue") +
    geom_rect(
        rect_df,
        aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"),
        fill="red",
        alpha=0.3,
        inherit_aes=False
    ) +
    theme_bw() +
    labs(
        title=f"Fly {FLY_ID} Trial {TRIAL_NUM} (ACV)\nInactive periods",
        x="Time (s)",
        y="Speed (mm/s)"
    ) +
    theme(
        axis_title=element_text(size=12),
        axis_text=element_text(size=10),
        plot_title=element_text(size=14, weight="bold")
    )
)

############################################################
# SAVE
############################################################

p.save(
    filename=str(OUT_FIG),
    dpi=300,
    width=12,
    height=3
)
print("Saved figure ->", OUT_FIG)
