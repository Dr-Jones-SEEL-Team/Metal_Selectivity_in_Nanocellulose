#One-Way ANOVA Code
#Runs the one-way ANOVA on replicate peak fluorescence values and includes optional assumption checks.
#Python packages used: pathlib, pandas, scipy
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
import pandas as pd
from scipy import stats

# DATA_FILE = Path("/path/to/peak_fluorescence_replicates.csv")
DATA_FILE =Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/emission_spectra/emission_spectrum_outputs/peak_fluorescence_replicates.csv")
OUTPUT_DIR = DATA_FILE.parent / "anova_outputs"
# Create the results folder if it does not already exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Keep groups in the desired analysis and reporting order.
GROUP_ORDER = ["Control", "Li", "Mn", "Ni", "Co"]

# Expected columns:
# Condition, Replicate, Peak_Intensity_au
data = pd.read_csv(DATA_FILE)

# Split replicate peak intensities into one array per condition for ANOVA.
groups = [
    data.loc[data["Condition"] == condition, "Peak_Intensity_au"].to_numpy()
    for condition in GROUP_ORDER
]

f_statistic, p_value = stats.f_oneway(*groups)

# ANOVA degrees of freedom depend on the number of groups and total observations.
k = len(groups)
n_total = sum(len(group) for group in groups)

# Assemble and save the overall test result.
anova_results = pd.DataFrame({
    "Test": ["One-way ANOVA"],
    "F_statistic": [f_statistic],
    "df_between": [k - 1],
    "df_within": [n_total - k],
    "p_value": [p_value],
})

print(anova_results.to_string(index=False))
anova_results.to_csv(OUTPUT_DIR / "one_way_anova_results.csv", index=False)

# Check whether residuals are approximately normal and group variances are similar.
# Residuals are each observation's difference from its condition mean.
group_means = data.groupby("Condition")["Peak_Intensity_au"].transform("mean")
residuals = data["Peak_Intensity_au"] - group_means

# Shapiro-Wilk tests residual normality; median-centered Levene tests equal variance.
shapiro_stat, shapiro_p = stats.shapiro(residuals)
levene_stat, levene_p = stats.levene(*groups, center="median")

# Collect and save the assumption-check results separately from the ANOVA.
assumption_checks = pd.DataFrame({
    "Test": [
        "Shapiro-Wilk test on ANOVA residuals",
        "Brown-Forsythe/Levene test",
    ],
    "Statistic": [shapiro_stat, levene_stat],
    "p_value": [shapiro_p, levene_p],
})

print("\nAssumption checks")
print(assumption_checks.to_string(index=False))
assumption_checks.to_csv(
    OUTPUT_DIR / "anova_assumption_checks.csv",
    index=False,
)