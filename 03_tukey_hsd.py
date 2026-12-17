#Tukey HSD Code
#Runs all pairwise Tukey HSD comparisons and extracts the control-versus-treatment comparisons used for significance labels.
#Python packages used: numpy, pandas, scipy, statsmodels, matplotlib, Pillow, scikit-image as applicable.
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
from math import sqrt
import pandas as pd
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# DATA_FILE = Path("/path/to/peak_fluorescence_replicates.csv")
DATA_FILE =Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/emission_spectra/emission_spectrum_outputs/peak_fluorescence_replicates.csv")
OUTPUT_DIR = DATA_FILE.parent / "tukey_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Expected columns:
# Condition, Replicate, Peak_Intensity_au
data = pd.read_csv(DATA_FILE)

tukey = pairwise_tukeyhsd(
    endog=data["Peak_Intensity_au"],
    groups=data["Condition"],
    alpha=0.05,
)

print(tukey)

tukey_table = pd.DataFrame(
    tukey._results_table.data[1:],
    columns=tukey._results_table.data[0],
)

tukey_table.to_csv(
    OUTPUT_DIR / "tukey_hsd_all_pairwise_results.csv",
    index=False,
)

group_stats = data.groupby("Condition")["Peak_Intensity_au"].agg(["mean", "sem"])
control_mean = group_stats.loc["Control", "mean"]
control_sem = group_stats.loc["Control", "sem"]

def p_to_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"

control_rows = []

for _, row in tukey_table.iterrows():
    group1 = str(row["group1"])
    group2 = str(row["group2"])

    if "Control" not in {group1, group2}:
        continue

    treatment = group2 if group1 == "Control" else group1
    adjusted_p = float(row["p-adj"])
    treatment_mean = group_stats.loc[treatment, "mean"]
    treatment_sem = group_stats.loc[treatment, "sem"]
    mean_difference = treatment_mean - control_mean
    relative_difference = mean_difference / control_mean * 100
    relative_difference_se = (
        sqrt(
            treatment_sem**2
            + (treatment_mean / control_mean) ** 2 * control_sem**2
        )
        / control_mean
        * 100
    )

    control_rows.append({
        "Comparison": f"Control vs {treatment}",
        "Treatment": treatment,
        "Mean_Difference": float(mean_difference),
        "Relative_Difference (%)": float(relative_difference),
        "Relative_Difference_SE (%)": float(relative_difference_se),
        "Adjusted_p_value": adjusted_p,
        "Significant": bool(row["reject"]),
        "Label": p_to_stars(adjusted_p),
    })

control_comparisons = pd.DataFrame(control_rows)
control_comparisons.to_csv(
    OUTPUT_DIR / "control_vs_treatment_tukey_results.csv",
    index=False,
)

print("\nControl comparisons")
print(control_comparisons.to_string(index=False))
