#Peak Fluorescence Bar Graph Code

#Creates the peak fluorescence bar graph with SEM error bars, raw replicate points, ANOVA text, and significance brackets.
#Python packages used: path, numpy, pandas, matplotlib
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CSV inputs: replicate peak measurements from 01, calculated ANOVA results from 02 and Tukey results from 03.
PEAK_FILE = Path("/path/to/peak_fluorescence_replicates.csv")
ANOVA_FILE = Path("/path/to/one_way_anova_results.csv")
TUKEY_FILE = Path("/path/to/control_vs_treatment_tukey_results.csv")

# Write chart files beside the peak-measurement input.
OUTPUT_DIR = PEAK_FILE.parent / "peak_bar_graph_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# This order is used consistently for bars, replicate points, and comparisons.
GROUP_ORDER = ["Control", "Li", "Mn", "Ni", "Co"]

peaks = pd.read_csv(PEAK_FILE)
anova = pd.read_csv(ANOVA_FILE)
comparisons = pd.read_csv(TUKEY_FILE)

# Calculate each condition's mean and SEM across its replicate measurements.
summary = (
    peaks.groupby("Condition", as_index=False)
    .agg(
        Mean=("Peak_Intensity_au", "mean"),
        SEM=("Peak_Intensity_au", "sem"),
        N=("Peak_Intensity_au", "count"),
    )
)

# Preserve the requested plot order instead of sorting conditions alphabetically.
summary["Condition"] = pd.Categorical(
    summary["Condition"],
    categories=GROUP_ORDER,
    ordered=True,
)
summary = summary.sort_values("Condition").reset_index(drop=True)

def add_bracket(ax, x1, x2, y, height, label):
    # Draws a significance bracket between two category positions on the x-axis.
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + height, y + height, y],
        linewidth=1.2,
        color="black",
    )
    ax.text(
        (x1 + x2) / 2,
        y + height,
        label,
        ha="center",
        va="bottom",
    )

x = np.arange(len(GROUP_ORDER))
means = summary["Mean"].to_numpy()
standard_error = summary["SEM"].to_numpy()

plt.rcParams['font.size'] = 18 #Used to scale for the paper 10 pt font at 55% reduction
fig, ax = plt.subplots(figsize=(6.3, 5.4))

colors = ['#006BA4', '#FF800E', '#ABABAB', '#595959',
                 '#5F9ED1', '#C85200', '#898989', '#A2C8EC', '#FFBC79', '#CFCFCF']

# Hatch patterns distinguish the categories in GROUP_ORDER.
hatches = ['', '//', '\\\\', 'xx', '..']

ax.bar(
    x,
    means,
    yerr=standard_error,
    linewidth=0.8,
    color=colors,
    hatch=hatches,
)

# Offset replicate points slightly so overlapping measurements remain visible.
jitter = np.array([-0.10, 0.00, 0.10])

for index, condition in enumerate(GROUP_ORDER):
    values = peaks.loc[
        peaks["Condition"] == condition,
        "Peak_Intensity_au",
    ].to_numpy()

    ax.scatter(
        np.full(len(values), index) + jitter[:len(values)],
        values,
        s=28,
        facecolors="black",
        edgecolors="black",
        linewidths=0.9,
        zorder=3,
    )

ax.set_xticks(x)
ax.set_xticklabels(GROUP_ORDER)
ax.set_ylabel("Peak Fluorescence Intensity (a.u.)")
 
# Look up each treatment's Tukey significance label for its Control comparison.
comparison_labels = comparisons.set_index("Treatment")["Label"].to_dict()

base = np.max(np.max(peaks["Peak_Intensity_au"]) + standard_error)
step = base * 0.12
height = base * 0.018

# Add one Control-versus-treatment bracket for each non-control condition.
for level, treatment in enumerate(["Li", "Mn", "Ni", "Co"]):
    add_bracket(
        ax,
        0,
        GROUP_ORDER.index(treatment),
        base + level * step,
        height,
        comparison_labels[treatment],
    )

ax.set_ylim(0, base + 4.75 * step)
fig.tight_layout()

# Save raster and vector versions of the figure.
for extension in ("png", "pdf", "svg"):
    fig.savefig(
        OUTPUT_DIR / f"peak_fluorescence_control_comparisons.{extension}",
        dpi=600,
        bbox_inches="tight",
    )

plt.close(fig)