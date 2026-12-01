# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from pathlib import Path
from plotnine import (
    ggplot, aes, geom_line, geom_rect, geom_hline, geom_text,
    facet_wrap, theme_bw, labs, theme, element_text, coord_cartesian
)

############################################################
# CONFIG
############################################################

BASE = Path("../behavioral_data")

FLY_ID = 390
TRIALS = [1, 2, 3, 4, 5, 6]

FPS = 5
DT = 1.0 / FPS

RESET_SPEED = 100.0     # teleport artefact
INACTIVE_SPEED = 1.0    # mm/s
INACTIVE_FRAMES = int(2 * FPS)  # 2 seconds

OUT_FIG = Path(f"figs/fly{FLY_ID}_all_trials_speed_inactive.png")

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

############################################################
# PROCESS ALL TRIALS
############################################################

all_speed = []
all_rects = []
labels = []

for trial in TRIALS:
    csv_path = BASE / f"fly{FLY_ID}" / f"trial{trial}.csv"
    if not csv_path.exists():
        continue

    df = pd.read_csv(csv_path)

    df["speed"] = compute_speed(df)

    # remove teleport frames
    df = df[df["speed"] <= RESET_SPEED].copy()
    df.reset_index(drop=True, inplace=True)

    df["inactive"] = detect_inactive(df["speed"])
    df["time"] = np.arange(len(df)) / FPS
    df["trial"] = trial

    # active fraction
    active_fraction = 1.0 - df["inactive"].mean()

    labels.append({
        "trial": trial,
        "x": df["time"].max() * 0.75,
        "y": df["speed"].max() * 0.9,
        "label": f"Active = {active_fraction:.2f}"
    })

    # inactive rectangles
    idx = np.where(df["inactive"])[0]
    if len(idx) > 0:
        start = idx[0]
        for i in range(1, len(idx)):
            if idx[i] != idx[i - 1] + 1:
                all_rects.append({
                    "trial": trial,
                    "xmin": start / FPS,
                    "xmax": idx[i - 1] / FPS,
                    "ymin": 0,
                    "ymax": df["speed"].max()
                })
                start = idx[i]
        all_rects.append({
            "trial": trial,
            "xmin": start / FPS,
            "xmax": idx[-1] / FPS,
            "ymin": 0,
            "ymax": df["speed"].max()
        })

    all_speed.append(df)

speed_df = pd.concat(all_speed, ignore_index=True)
rect_df = pd.DataFrame(all_rects)
label_df = pd.DataFrame(labels)

############################################################
# PLOT
############################################################

p = (
    ggplot(speed_df, aes(x="time", y="speed")) +
    geom_line(color="black") +
    geom_hline(yintercept=INACTIVE_SPEED, linetype="dashed", color="blue") +
    geom_rect(
        rect_df,
        aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"),
        fill="red",
        alpha=0.25,
        inherit_aes=False
    ) +
    geom_text(
        label_df,
        aes(x="x", y="y", label="label"),
        inherit_aes=False,
        size=9
    ) +
    facet_wrap("~trial", ncol=1, scales="free_x") +
    coord_cartesian(ylim=(0, 20)) +
    theme_bw() +
    labs(
        title=f"Fly {FLY_ID} - Speed and Inactive Periods (All Trials)",
        x="Time (s)",
        y="Speed (mm/s)"
    ) +
    theme(
        axis_title=element_text(size=11),
        axis_text=element_text(size=9),
        strip_text=element_text(size=10, weight="bold"),
        plot_title=element_text(size=14, weight="bold")
    )
)

############################################################
# SAVE
############################################################

p.save(
    filename=str(OUT_FIG),
    dpi=300,
    width=14,
    height=12
)

print("Saved figure ->", OUT_FIG)
