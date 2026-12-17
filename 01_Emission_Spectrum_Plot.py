#Emission Spectrum Plotting Code
#Reads replicate fluorometer CSV files, calculates mean ± SD spectra, and exports publication-quality emission plots.</p>
#Python packages used: numpy, pandas, scipy, statsmodels, matplotlib, Pillow, scikit-image as applicable.
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# DATA_DIR = Path("/path/to/your/data")
DATA_DIR = Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/emission_spectra")
OUTPUT_DIR = DATA_DIR / "emission_spectrum_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["Control", "Li", "Mn", "Ni", "Co"]

FILES = {
    "Control": ["control_rep1.csv", "control_rep2.csv", "control_rep3.csv"],
    "Li": ["li_rep1.csv", "li_rep2.csv", "li_rep3.csv"],
    "Mn": ["mn_rep1.csv", "mn_rep2.csv", "mn_rep3.csv"],
    "Ni": ["ni_rep1.csv", "ni_rep2.csv", "ni_rep3.csv"],
    "Co": ["co_rep1.csv", "co_rep2.csv", "co_rep3.csv"],
}

def read_edinburgh_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, dtype=str, encoding_errors="replace")
    wavelength = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    intensity = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    keep = wavelength.notna() & intensity.notna()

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

for condition in GROUP_ORDER:
    for replicate, filename in enumerate(FILES[condition], start=1):
        scan = read_edinburgh_csv(DATA_DIR / filename)
        scan["Condition"] = condition
        scan["Replicate"] = replicate
        records.append(scan)

all_data = pd.concat(records, ignore_index=True)

summary = (
    all_data.groupby(["Condition", "Wavelength_nm"], as_index=False)
    .agg(
        Mean_Intensity_au=("Intensity_au", "mean"),
        SEM_Intensity_au=("Intensity_au", "sem"),
        SD_Intensity_au=("Intensity_au", "std"),
        N=("Intensity_au", "count"),
    )
)

# Condition, Replicate, Peak_Intensity_au
peak_summary = (
    all_data.groupby(["Condition", "Replicate"], as_index=False)
    .agg(Peak_Intensity_au=("Intensity_au", "max"))
)
peak_summary.to_csv(OUTPUT_DIR / "peak_fluorescence_replicates.csv", index=False)

fig, ax = plt.subplots(figsize=(7.2, 5.4))

colors = ['#006BA4', '#FF800E', '#ABABAB', '#595959',
                 '#5F9ED1', '#C85200', '#898989', '#A2C8EC', '#FFBC79', '#CFCFCF']
markers = ['o', 's', '^', 'D', '*']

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

ax.set_xlabel("Emission Wavelength (nm)", fontweight="bold")
ax.set_ylabel("Fluorescence Intensity (a.u.)", fontweight="bold")
ax.legend(frameon=False, prop={"weight": "bold"})

for tick in ax.get_xticklabels() + ax.get_yticklabels():
    tick.set_fontweight("bold")

ax.yaxis.get_offset_text().set_fontweight("bold")
fig.tight_layout()

for extension in ("png", "pdf", "svg"):
    fig.savefig(
        OUTPUT_DIR / f"metal_dependent_fluorescence.{extension}",
        dpi=600,
        bbox_inches="tight",
    )

summary.to_csv(OUTPUT_DIR / "emission_spectrum_summary.csv", index=False)
plt.close(fig)