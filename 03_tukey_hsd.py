#Tukey HSD Code
#Runs all pairwise Tukey HSD comparisons and extracts the control-versus-treatment comparisons used for significance labels.
#Python packages used: pathlib, numpy, pandas, statsmodels
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
from math import sqrt
import pandas as pd
from statsmodels.stats.multicomp import pairwise_tukeyhsd

DATA_FILE = Path("/path/to/peak_fluorescence_replicates.csv")
OUTPUT_DIR = DATA_FILE.parent / "tukey_outputs"
# Create the output folder if it does not already exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Expected columns:
# Condition, Replicate, Peak_Intensity_au
data = pd.read_csv(DATA_FILE)

# Compare every condition with every other condition using Tukey HSD.
tukey = pairwise_tukeyhsd(
    endog=data["Peak_Intensity_au"],
    groups=data["Condition"],
    alpha=0.05,
)

# Print the Tukey HSD summary table to the console for quick inspection.
print(tukey)

# Convert the statsmodels result table to a DataFrame for CSV export and filtering.
tukey_table = pd.DataFrame(
    tukey._results_table.data[1:],
    columns=tukey._results_table.data[0],
)

# Save the complete set of pairwise comparisons.
tukey_table.to_csv(
    OUTPUT_DIR / "tukey_hsd_all_pairwise_results.csv",
    index=False,
)

# Calculate each condition's mean and standard error for relative comparisons.
group_stats = data.groupby("Condition")["Peak_Intensity_au"].agg(["mean", "sem"])
control_mean = group_stats.loc["Control", "mean"]
control_sem = group_stats.loc["Control", "sem"]

def p_to_stars(p_value: float) -> str:
    """Convert an adjusted p-value to the conventional significance label."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"

control_rows = []

# Keep only comparisons involving Control for the downstream plot annotations.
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
    # Express the treatment-control difference as a percentage of the control mean.
    relative_difference = mean_difference / control_mean * 100
    # Propagate both groups' SEMs through the relative-difference calculation.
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

# Export the control-versus-treatment subset with relative effect estimates.
control_comparisons = pd.DataFrame(control_rows)
control_comparisons.to_csv(
    OUTPUT_DIR / "control_vs_treatment_tukey_results.csv",
    index=False,
)