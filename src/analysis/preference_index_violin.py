#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
from plotnine import (
    ggplot, aes, geom_violin, geom_jitter,
    theme_bw, labs
)

# ---------------------------------------------
# CONFIG
# ---------------------------------------------

ODOR_ORDER = ["ACV", "AIR", "BEN"]

analysis_dir = Path(__file__).resolve().parent
summary_csv = analysis_dir / "preference_index.csv"  # from earlier pipeline

# ---------------------------------------------
# LOAD DATA
# ---------------------------------------------

df = pd.read_csv(summary_csv)

# Map raw odor labels  ACV / AIR / BEN
def simplify_odor(label):
    l = label.upper()
    if "ACV" in l:
        return "ACV"
    if "AIR" in l:
        return "AIR"
    if "BEN" in l:
        return "BEN"
    return None

df["odor_simple"] = df["odor"].apply(simplify_odor)
df = df[df["odor_simple"].isin(ODOR_ORDER)].copy()

df["odor_simple"] = pd.Categorical(
    df["odor_simple"], categories=ODOR_ORDER, ordered=True
)

# Order trials per fly per odor
df = df.sort_values(["fly", "odor_simple", "trial"])

df["trial_index_within_odor"] = (
    df.groupby(["fly", "odor_simple"]).cumcount() + 1
)

df["trial_index_within_odor"] = df["trial_index_within_odor"].map(
    lambda n: "first" if n == 1 else ("second" if n == 2 else "other")
)

# ---------------------------------------------
# VIOLIN PLOT
# ---------------------------------------------

p = (
    ggplot(df, aes(x="odor_simple", y="final_PI"))
    + geom_violin()
    + geom_jitter(
        aes(color="trial_index_within_odor"),
        width=0.1, height=0, size=2
    )
    + theme_bw()
    + labs(
        title="All flies: Preference Index per odor",
        x="Odor",
        y="Preference Index",
        color="Trial index within odor"
    )
)

out_path = analysis_dir / "figs/all_flies_preference_index_violin.png"
p.save(out_path, dpi=300)
print("Saved:", out_path)
