#!/usr/bin/env python3
"""
Pretty trajectory visualization for a single fly using plotnine.

- 2x3 facet layout: one panel per trial
- circular arena, inner radius, center dot
- trajectory colored by time
- line is broken at resets (jumps) when the fly reaches center or outer wall
"""

from pathlib import Path
import numpy as np
import pandas as pd
from plotnine import (
    ggplot, aes, geom_raster, geom_path, geom_point,
    facet_wrap, coord_fixed, theme_void, labs, theme,
    element_text, element_rect, scale_fill_gradient, scale_color_cmap
)

# ------------ CONFIG ------------ #

FLY_ID = 362          # <--- change fly here

CX, CY = 500.0, 500.0
R_OUTER = 500.0
R_INNER = 250.0

# thresholds to detect resets (center or outer hits)
CENTER_THRESH = 15.0   # r < this and next r >> -> center reset
OUTER_HIGH = 490.0     # r > this and next r << -> outer reset
MIDDLE_LOW = 200.0
MIDDLE_HIGH = 400.0

# background gradient values (just visual, not for analysis)
C_CENTER = 1.0
C_EDGE = 0.2

# ------------------------------- #

def build_background_grid(n_points=140):
    """
    Soft radial background: dark in center, light at edge.
    Returns dataframe with x,y,conc.
    """
    xs = np.linspace(CX - R_OUTER, CX + R_OUTER, n_points)
    ys = np.linspace(CY - R_OUTER, CY + R_OUTER, n_points)
    gx, gy = np.meshgrid(xs, ys)

    dx = gx - CX
    dy = gy - CY
    r = np.sqrt(dx**2 + dy**2)

    conc = np.full_like(r, np.nan, dtype=float)
    inside = r <= R_OUTER
    # linear mapping from center to edge
    conc[inside] = C_CENTER - (C_CENTER - C_EDGE) * (r[inside] / R_OUTER)

    bg = pd.DataFrame({
        "x": gx.flatten(),
        "y": gy.flatten(),
        "conc": conc.flatten()
    }).dropna(subset=["conc"])

    return bg

def build_circles():
    """
    Inner + outer circle coordinates for plotting.
    """
    theta = np.linspace(0, 2*np.pi, 361)
    data = []
    for radius, ctype in [(R_OUTER, "outer"), (R_INNER, "inner")]:
        xs = CX + radius * np.cos(theta)
        ys = CY + radius * np.sin(theta)
        data.append(pd.DataFrame({"x": xs, "y": ys, "circle_type": ctype}))
    return pd.concat(data, ignore_index=True)

def detect_segments(df):
    """
    Detect reset events and assign a segment id so that
    trajectory lines are broken at resets.

    Returns:
        df with added 'segment_id' column.
    """
    x = df["x"].to_numpy()
    y = df["y"].to_numpy()
    r = np.sqrt((x - CX)**2 + (y - CY)**2)

    # detect indices where frame i is just before a reset (i -> i+1 jump)
    center_resets = (r < CENTER_THRESH) & (np.roll(r, -1) > MIDDLE_LOW)
    outer_resets = (r > OUTER_HIGH) & (np.roll(r, -1) < MIDDLE_HIGH)
    reset_flag = center_resets | outer_resets

    # segment id: increment AFTER a reset, so boundary is between i and i+1
    # segment_id[0] = 0; when reset_flag[i] True, frames i+1 onward get new id
    seg_id = np.cumsum(np.r_[0, reset_flag[:-1]])

    df = df.copy()
    df["segment_id"] = seg_id
    return df

def main():
    # assume script in matrixStatic/analysis
    analysis_dir = Path(__file__).resolve().parent
    root_dir = analysis_dir.parent
    behav_dir = root_dir / "behavioral_data"

    # ----- odor order for this fly -----
    data_rec_path = behav_dir / "Data_recordings.xlsx"
    data_rec = pd.read_excel(data_rec_path)
    row = data_rec.loc[data_rec["Individual ID"] == FLY_ID]
    if row.empty:
        raise RuntimeError(f"No row for fly {FLY_ID} in Data_recordings.xlsx")
    row = row.iloc[0]
    odor_order_str = str(row["Odor order"])
    odor_list = [o.strip() for o in odor_order_str.split(",")]

    # ----- load trials -----
    fly_dir = behav_dir / f"fly{FLY_ID}"
    trial_paths = sorted(
        [p for p in fly_dir.glob("trial*.csv") if "_bg" not in p.name]
    )
    if not trial_paths:
        raise RuntimeError(f"No trial*.csv (excluding *_bg) found in {fly_dir}")

    traj_frames = []
    for idx, path in enumerate(trial_paths):
        trial_num = idx + 1
        df = pd.read_csv(path)

        # time: use 'currTime' if available; else index * 0.2 s
        if "currTime" in df.columns:
            t = df["currTime"].to_numpy()
        else:
            t = np.arange(len(df)) * 0.2

        odor = odor_list[trial_num - 1] if trial_num <= len(odor_list) else "NA"

        tmp = pd.DataFrame({
            "x": df["x"].to_numpy(),
            "y": df["y"].to_numpy(),
            "time_s": t,
            "trial_num": trial_num,
            "trial_label": f"trial {trial_num}",
            "odor": odor
        })
        tmp = detect_segments(tmp)
        traj_frames.append(tmp)

    # facet label: trial on top, odor below
    traj_df = pd.concat(traj_frames, ignore_index=True)

    # facet label: trial on top, odor below
    traj_df["facet_label"] = traj_df["trial_label"] + "\n" + traj_df["odor"]

    # build group_id so each (trial, segment) is plotted as separate path
    traj_df["group_id"] = (
        traj_df["facet_label"].astype(str) + "_" + traj_df["segment_id"].astype(str)
    )
    # ----- background + circles per facet -----
    bg_base = build_background_grid()
    circles_base = build_circles()
    center_base = pd.DataFrame({"x": [CX], "y": [CY]})

    facets = traj_df["facet_label"].unique()
    bg_list = []
    circ_list = []
    center_list = []

    for flab in facets:
        bg_tmp = bg_base.copy()
        bg_tmp["facet_label"] = flab
        bg_list.append(bg_tmp)

        c_tmp = circles_base.copy()
        c_tmp["facet_label"] = flab
        circ_list.append(c_tmp)

        cen_tmp = center_base.copy()
        cen_tmp["facet_label"] = flab
        center_list.append(cen_tmp)

    bg_df = pd.concat(bg_list, ignore_index=True)
    circ_df = pd.concat(circ_list, ignore_index=True)
    center_df = pd.concat(center_list, ignore_index=True)

    # ----- plotting -----
    p = (
        ggplot()
        # soft radial background
        + geom_raster(
            bg_df,
            aes("x", "y", fill="conc"),
        )
        # arena circles
        
        + geom_path(
            circ_df,
            aes("x", "y", group="circle_type"),
            color="#ff4d4d",  # soft red
            size=0.9,
        )
        # center dot
        + geom_point(
            center_df,
            aes("x", "y"),
            color="#ff4d4d",
            size=2.5,
        )
        # trajectory, broken at resets, colored by time
        + geom_path(
            traj_df,
            aes("x", "y", group="group_id", color="time_s"),
            size=0.9,
            lineend="round",
        )        
        + coord_fixed()
        + facet_wrap("facet_label", nrow=2)
        # subtle grey gradient background
        + scale_fill_gradient(low="#f8f8f8", high="#cccccc", guide=None)
        # nice colormap for time
        + scale_color_cmap(name="Time (s)", cmap_name="viridis")
        + theme_void()
        + theme(
            strip_text=element_text(size=7, weight="bold"),
            legend_title=element_text(size=7),
            legend_text=element_text(size=6),
            # legend_key_height=6,
            # legend_key_width=6,
            # legend_position=(0.85, 0.15),
            # legend_background=element_rect(fill="white", alpha=0.6, color=None),
            # plot_title=element_text(size=9, weight="bold"),
            plot_margin=0.05
        )
        + labs(
            title=""
        )
        + coord_fixed(expand=False)
    )

    print(p)
    out_path = analysis_dir / f"fly{FLY_ID}_pretty_trajectories.png"
    p.save(out_path, dpi=300)
    print(f"Saved pretty trajectory plot to {out_path}")

if __name__ == "__main__":
    main()
