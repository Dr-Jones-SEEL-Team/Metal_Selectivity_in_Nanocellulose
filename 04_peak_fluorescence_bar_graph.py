#Peak Fluorescence Bar Graph Code

#Creates the peak fluorescence bar graph with SD error bars, raw replicate points, ANOVA text, and significance brackets.
#Python packages used: numpy, pandas, scipy, statsmodels, matplotlib, Pillow, scikit-image as applicable.
#Edit the file paths and filenames near the top of the script before running it on your computer.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PEAK_FILE =Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/emission_spectra/emission_spectrum_outputs/peak_fluorescence_replicates.csv")
# PEAK_FILE = Path("/path/to/peak_fluorescence_replicates.csv")
# ANOVA_FILE = Path("/path/to/one_way_anova_results.csv")
ANOVA_FILE = Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/emission_spectra/emission_spectrum_outputs/anova_outputs/one_way_anova_results.csv")
# TUKEY_FILE = Path("/path/to/control_vs_treatment_tukey_results.csv")
TUKEY_FILE = Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/emission_spectra/emission_spectrum_outputs/tukey_outputs/control_vs_treatment_tukey_results.csv")

OUTPUT_DIR = PEAK_FILE.parent / "peak_bar_graph_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["Control", "Li", "Mn", "Ni", "Co"]

peaks = pd.read_csv(PEAK_FILE)
anova = pd.read_csv(ANOVA_FILE)
comparisons = pd.read_csv(TUKEY_FILE)

summary = (
    peaks.groupby("Condition", as_index=False)
    .agg(
        Mean=("Peak_Intensity_au", "mean"),
        SEM=("Peak_Intensity_au", "sem"),
        N=("Peak_Intensity_au", "count"),
    )
)

summary["Condition"] = pd.Categorical(
    summary["Condition"],
    categories=GROUP_ORDER,
    ordered=True,
)
summary = summary.sort_values("Condition").reset_index(drop=True)

def add_bracket(ax, x1, x2, y, height, label):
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
        fontweight="bold",
    )

x = np.arange(len(GROUP_ORDER))
means = summary["Mean"].to_numpy()
standard_error = summary["SEM"].to_numpy()

fig, ax = plt.subplots(figsize=(6.3, 5.4))

# colors = ['#332288', '#88CCEE', '#44AA99', '#DDCC77', '#CC6677']
colors = ['#006BA4', '#FF800E', '#ABABAB', '#595959',
                 '#5F9ED1', '#C85200', '#898989', '#A2C8EC', '#FFBC79', '#CFCFCF']

hatches = ['', '//', '\\\\', 'xx', '..']

ax.bar(
    x,
    means,
    yerr=standard_error,
    # capsize=4,
    # edgecolor="black",
    linewidth=0.8,
    color=colors,
    hatch=hatches,
)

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
ax.set_xticklabels(GROUP_ORDER, fontweight="bold")
ax.set_ylabel("Peak Fluorescence Intensity (a.u.)", fontweight="bold")

for tick in ax.get_yticklabels():
    tick.set_fontweight("bold")

ax.yaxis.get_offset_text().set_fontweight("bold")

f_value = float(anova.loc[0, "F_statistic"])
p_value = float(anova.loc[0, "p_value"])

## Figure Title
# ax.text(
#     0.5,
#     1.03,
#     f"One-way ANOVA: F = {f_value:.2f}, p = {p_value:.2e}",
#     transform=ax.transAxes,
#     ha="center",
#     va="bottom",
#     fontweight="bold",
# )

comparison_labels = comparisons.set_index("Treatment")["Label"].to_dict()

base = np.max(means + standard_error)
step = base * 0.12
height = base * 0.018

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

for extension in ("png", "pdf", "svg"):
    fig.savefig(
        OUTPUT_DIR / f"peak_fluorescence_control_comparisons.{extension}",
        dpi=600,
        bbox_inches="tight",
    )

plt.close(fig)