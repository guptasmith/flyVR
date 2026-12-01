#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use('Agg')  # Forces a headless backend so it doesn't crash looking for a display

import pandas as pd
from plotnine import (
    ggplot, aes, geom_violin, geom_jitter,
    theme_bw, theme, labs, element_text
)
# ... rest of your code ...

# ---------------- CONFIG ----------------
CSV_FILE = "all_flies_radial_displacement.csv"
OUTPUT_FILE = "all_flies_radial_displacement_violin_bw.png"

# ---------------- MAIN ----------------

def main():
    # 1. Load the data
    try:
        data = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        print(f"Error: {CSV_FILE} not found. Please ensure it is in the same directory.")
        return

    # 2. Clean and structure the categorical axis
    # Capitalize 'first'/'second' and lock the order so 'First' always appears before 'Second'
    data['trial_index_within_odor'] = data['trial_index_within_odor'].str.capitalize()
    data['trial_index_within_odor'] = pd.Categorical(
        data['trial_index_within_odor'], 
        categories=["First", "Second"], 
        ordered=True
    )

    # 3. Build the plotnine figure
    # Note: By NOT mapping 'fill' or 'color' to the x-axis variable in aes(), 
    # we enforce that both violins share the exact same black/white styling.
    p = (
        ggplot(data, aes(x="trial_index_within_odor", y="displacement_mm"))
        
        # Base Violin: White fill, black outline
        + geom_violin(fill="white", color="black", size=0.8, alpha=1.0)
        
        # Option A: Inner Boxplot (Uncomment the line below if you prefer a box over jitter dots)
        # + geom_boxplot(width=0.1, fill="darkgray", color="black", outlier_shape="")
        
        # Option B: Jittered Points (Taken from your active_fraction_all_flies.py style)
        + geom_jitter(width=0.15, size=1.5, color="black", alpha=0.4)
        
        # Clean Black & White academic theme
        + theme_bw()
        + theme(
            text=element_text(color="black"),
            plot_title=element_text(face="bold", size=14, hjust=0.5),
            axis_title=element_text(face="bold", size=12),
            axis_text=element_text(size=10)
        )
        
        # Labels and Titles
        + labs(
            title="Radial Displacement by Trial Period",
            x="Trial Period",
            y="Radial Displacement (mm)"
        )
    )

    # 4. Save the plot
    # Adjust width and height as needed for your manuscript
    p.save(OUTPUT_FILE, width=6, height=5, dpi=300, verbose=False)
    print(f"Successfully saved black and white plotnine violin plot to {OUTPUT_FILE}")

    # (Optional) Display the plot if running in an interactive environment like Jupyter
    # print(p)

if __name__ == "__main__":
    main()
