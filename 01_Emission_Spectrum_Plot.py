#Emission Spectrum Plotting Code
#Reads replicate fluorometer CSV files, calculates mean ± SD spectra, and exports emission plots with SD banded mean curves.
#Python packages used: pathlib,numpy, pandas, matplotlib
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# DATA_DIR = Path("/path/to/your/data")
DATA_DIR = Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/emission_spectra")
OUTPUT_DIR = DATA_DIR / "emission_spectrum_outputs"
# Create the output folder before writing the generated files.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Use the same condition order for summaries, plot colors, and legend entries.
GROUP_ORDER = ["Control", "Li", "Mn", "Ni", "Co"]

# List the replicate scans belonging to each experimental condition.
FILES = {
    "Control": ["control_rep1.csv", "control_rep2.csv", "control_rep3.csv"],
    "Li": ["li_rep1.csv", "li_rep2.csv", "li_rep3.csv"],
    "Mn": ["mn_rep1.csv", "mn_rep2.csv", "mn_rep3.csv"],
    "Ni": ["ni_rep1.csv", "ni_rep2.csv", "ni_rep3.csv"],
    "Co": ["co_rep1.csv", "co_rep2.csv", "co_rep3.csv"],
}

def read_edinburgh_csv(path: Path) -> pd.DataFrame:
    # Read columns as text so headers or instrument metadata can be filtered safely.
    raw = pd.read_csv(path, header=None, dtype=str, encoding_errors="replace")
    wavelength = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    intensity = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    # Keep only rows where both wavelength and intensity are numeric.
    keep = wavelength.notna() & intensity.notna()

    # Sort scans by wavelength and remove repeated wavelength readings.
    return (
        pd.DataFrame({
            "Wavelength_nm": wavelength[keep].astype(float),
            "Intensity_au": intensity[keep].astype(float),
        })
        .sort_values("Wavelength_nm")
        .drop_duplicates("Wavelength_nm")
        .reset_index(drop=True)
    )

records = []

# Load every replicate and tag its rows with condition and replicate identifiers.
for condition in GROUP_ORDER:
    for replicate, filename in enumerate(FILES[condition], start=1):
        scan = read_edinburgh_csv(DATA_DIR / filename)
        scan["Condition"] = condition
        scan["Replicate"] = replicate
        records.append(scan)

all_data = pd.concat(records, ignore_index=True)

# Summarize replicate intensity at each wavelength within each condition.
summary = (
    all_data.groupby(["Condition", "Wavelength_nm"], as_index=False)
    .agg(
        Mean_Intensity_au=("Intensity_au", "mean"),
        SEM_Intensity_au=("Intensity_au", "sem"),
        SD_Intensity_au=("Intensity_au", "std"),
        N=("Intensity_au", "count"),
    )
)

# Find and save one maximum intensity for each condition-replicate pair.
peak_summary = (
    all_data.groupby(["Condition", "Replicate"], as_index=False)
    .agg(Peak_Intensity_au=("Intensity_au", "max"))
)
peak_summary.to_csv(OUTPUT_DIR / "peak_fluorescence_replicates.csv", index=False)

plt.rcParams['font.size'] = 18 #Used to scale for the paper 10 pt font at 55% reduction
fig, ax = plt.subplots(figsize=(6.3, 5.4))

# Assign consistent colors and marker shapes to conditions.
colors = ['#006BA4', '#FF800E', '#ABABAB', '#595959',
                 '#5F9ED1', '#C85200', '#898989', '#A2C8EC', '#FFBC79', '#CFCFCF']
markers = ['o', 's', '^', 'D', '*']


# Plot each condition's mean spectrum with a band showing mean ± SD.
for i, condition in enumerate(GROUP_ORDER):
    d = summary[summary["Condition"] == condition].sort_values("Wavelength_nm")
    x = d["Wavelength_nm"].to_numpy()
    mean = d["Mean_Intensity_au"].to_numpy()
    sem = d["SEM_Intensity_au"].fillna(0).to_numpy()
    sd = d["SD_Intensity_au"].fillna(0).to_numpy()
    line = ax.plot(x, mean, linewidth=2, label=condition,color = colors[i])[0]
    ax.fill_between(
        x,
        mean -  sd,
        mean + sd,
        color=line.get_color(),
        alpha=0.20,
        linewidth=0,
    )

ax.set_xlabel("Emission Wavelength (nm)")
ax.set_ylabel("Fluorescence Intensity (a.u.)")
ax.legend(frameon=False)

fig.tight_layout()

# Export the plot in raster and vector formats for reuse in documents.
for extension in ("png", "pdf", "svg"):
    fig.savefig(
        OUTPUT_DIR / f"metal_dependent_fluorescence.{extension}",
        dpi=600,
        bbox_inches="tight",
    )

# Save the wavelength-level statistics used to produce the plot.
summary.to_csv(OUTPUT_DIR / "emission_spectrum_summary.csv", index=False)
plt.close(fig)