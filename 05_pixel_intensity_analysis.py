#UV Image Pixel-Intensity Analysis Code
#Detects five fluorescent hydrogel regions, normalizes luminance to the 100:0 mean, and summarizes Li:Co comparisons.
#Python packages used: pathlib, dataclasses, typing, numpy, pandas, scipy, statsmodels, matplotlib, Pillow, scikit-image as applicable.
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from PIL import Image
from scipy.stats import f_oneway, spearmanr
from skimage import color, measure, morphology
from statsmodels.stats.multicomp import pairwise_tukeyhsd

DATA_DIR = Path("/path/to/uv/images")
OUTPUT_DIR = DATA_DIR / "pixel_intensity_outputs"
# Create the output directory so QC images, measurements, and plots can be saved.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_FILES = [
    "Pixel-Intensity-Image1.jpeg",
    "Pixel-Intensity-Image2.jpeg",
    "Pixel-Intensity-Image3.jpeg",
]

RATIOS_TOP_TO_BOTTOM = ["100:0", "80:20", "50:50", "20:80", "0:100"]

# Store the position, size, and pixel mask for each segmented gel.
@dataclass
class DetectedGel:
    centroid_y: float
    centroid_x: float
    area: int
    mask: np.ndarray

def luminance_score(rgb: np.ndarray) -> np.ndarray:
    # Convert sRGB channel values to linear light before calculating luminance.
    rgb_srgb = rgb.astype(np.float32) / 255.0
    rgb_linear = np.where(
        rgb_srgb <= 0.04045,
        rgb_srgb / 12.92,
        ((rgb_srgb + 0.055) / 1.055) ** 2.4,
    )
    # Standard relative-luminance weighting for linear RGB channels.
    luminance = (
        0.2126 * rgb_linear[..., 0]
        + 0.7152 * rgb_linear[..., 1]
        + 0.0722 * rgb_linear[..., 2]
    )
    return 255.0 * luminance

def cyan_rank_score(rgb: np.ndarray) -> np.ndarray:
    # Favor cyan/blue pixels when ranking candidate regions as likely gels.
    arr = rgb.astype(np.float32)
    red = arr[..., 0]
    green = arr[..., 1]
    blue = arr[..., 2]
    return np.clip(0.50 * green + 0.50 * blue - 0.35 * red, 0, 255)

def detect_five_gels(rgb: np.ndarray) -> List[DetectedGel]:
    # Build a pixel mask from cyan pixels and bright, nearly white pixels.
    rgb_float = rgb.astype(np.float32) / 255.0
    hsv = color.rgb2hsv(rgb_float)

    hue = hsv[..., 0]
    saturation = hsv[..., 1]
    value = hsv[..., 2]

    cyan_candidate = (
        (hue >= 0.43)
        & (hue <= 0.62)
        & (saturation >= 0.15)
        & (value >= 0.40)
    )
    # Hue is unreliable for bright, nearly white fluorescent pixels.
    pale_candidate = (
        (saturation < 0.15)
        & (value >= 0.72)
        & (rgb_float[..., 1] >= rgb_float[..., 0])
        & (rgb_float[..., 2] >= rgb_float[..., 0])
    )
    candidate = cyan_candidate | pale_candidate

    # Clean speckles, connect small gaps, and fill small holes in gel masks.
    candidate = morphology.remove_small_objects(candidate, min_size=120)
    candidate = morphology.binary_closing(candidate, morphology.disk(4))
    candidate = morphology.binary_dilation(candidate, morphology.disk(2))
    candidate = morphology.remove_small_holes(candidate, area_threshold=150)

    # Label connected candidate areas so each can be evaluated as a region.
    labels = measure.label(candidate)
    regions = measure.regionprops(labels)

    image_height, image_width = candidate.shape
    plausible = []

    # Ignore regions outside the expected image area or size range.
    for region in regions:
        center_y, center_x = region.centroid

        if not (0.15 * image_width <= center_x <= 0.85 * image_width):
            continue
        if not (0.08 * image_height <= center_y <= 0.92 * image_height):
            continue
        if not (120 <= region.area <= 10000):
            continue

        plausible.append(
            DetectedGel(
                centroid_y=float(center_y),
                centroid_x=float(center_x),
                area=int(region.area),
                mask=(labels == region.label),
            )
        )

    if len(plausible) < 5:
        raise RuntimeError(
            f"Only {len(plausible)} plausible gels were detected. "
            "Adjust the HSV thresholds or crop the image."
        )

    # Rank plausible regions by cyan/blue signal, with a slight center preference.
    ranking_image = cyan_rank_score(rgb)
    ranked = []

    for gel in plausible:
        brightness = float(ranking_image[gel.mask].mean())
        center_penalty = abs(gel.centroid_x - image_width / 2) / image_width
        ranking_score = brightness - 60.0 * center_penalty
        ranked.append((ranking_score, gel))

    # Keep the five strongest candidates, then label them from top to bottom.
    selected = [
        gel for _, gel in sorted(ranked, key=lambda item: item[0], reverse=True)[:5]
    ]
    selected.sort(key=lambda gel: gel.centroid_y)
    return selected

def save_qc_overlay(rgb, gels, output_file):
    # Save the source image with each mask boundary and numbered gel location.
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(rgb)

    for number, gel in enumerate(gels, start=1):
        contours = measure.find_contours(gel.mask.astype(float), 0.5)

        for contour in contours:
            ax.plot(contour[:, 1], contour[:, 0], linewidth=1.5)

        ax.annotate(
            str(number),
            xy=(gel.centroid_x, gel.centroid_y),
            xytext=(8, 8),
            textcoords="offset points",
            ha="left",
            va="bottom",
            color="white",
            fontweight="bold",
            fontsize=13,
            path_effects=[
                path_effects.withStroke(linewidth=2, foreground="black")
            ],
        )

    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

records = []

# Segment each image, create its QC overlay, and measure luminance within each gel.
for replicate, filename in enumerate(IMAGE_FILES, start=1):
    rgb = np.asarray(Image.open(DATA_DIR / filename).convert("RGB"))
    gels = detect_five_gels(rgb)
    luminance_image = luminance_score(rgb)

    save_qc_overlay(
        rgb,
        gels,
        OUTPUT_DIR / f"segmentation_qc_replicate_{replicate}.png",
    )

    # Average the linear-light luminance values over each gel's segmented pixels.
    raw_luminances = [
        float(luminance_image[gel.mask].mean())
        for gel in gels
    ]

    for position, (ratio, gel, raw_luminance) in enumerate(
        zip(RATIOS_TOP_TO_BOTTOM, gels, raw_luminances),
        start=1,
    ):
        lithium_percent, cobalt_percent = [
            int(value) for value in ratio.split(":")
        ]

        # Record the gel's known composition, location, measured signal, and area.
        records.append({
            "Replicate": replicate,
            "Source_File": filename,
            "Position_top_to_bottom": position,
            "Li_percent": lithium_percent,
            "Co_percent": cobalt_percent,
            "Li_Co_ratio": ratio,
            "Mean_Luminance_0_255": raw_luminance,
            "Pixels_measured": int(gel.mask.sum()),
        })

measurements = pd.DataFrame(records)
# Use the mean raw luminance of all 100:0 gels as the shared normalization baseline.
reference_luminance = measurements.loc[
    measurements["Li_percent"] == 100,
    "Mean_Luminance_0_255",
].mean()
measurements["Luminance_percent_of_100Li_mean"] = (
    100.0 * measurements["Mean_Luminance_0_255"] / reference_luminance
)
measurements.to_csv(
    OUTPUT_DIR / "pixel_intensity_measurements.csv",
    index=False,
)

# Summarize normalized replicate luminance for each composition.
summary = (
    measurements.groupby("Li_Co_ratio", as_index=False)
    .agg(
        Mean = ("Luminance_percent_of_100Li_mean", "mean"),
        SD = ("Luminance_percent_of_100Li_mean", "std"),
        SEM = ("Luminance_percent_of_100Li_mean", "sem"),
    )
)

summary["Li_Co_ratio"] = pd.Categorical(
    summary["Li_Co_ratio"],
    categories=RATIOS_TOP_TO_BOTTOM,
    ordered=True,
)

summary = summary.sort_values("Li_Co_ratio").reset_index(drop=True)

# Prepare one replicate-value array per composition for the statistical tests.
groups = [
    measurements.loc[
        measurements["Li_Co_ratio"] == ratio,
        "Luminance_percent_of_100Li_mean",
    ].to_numpy()
    for ratio in RATIOS_TOP_TO_BOTTOM
]
anova_f_statistic, anova_p_value = f_oneway(*groups)
# Calculate the conventional degrees of freedom for a one-way ANOVA.
anova_df_between = len(groups) - 1
anova_df_within = sum(len(group) for group in groups) - len(groups)
summary["ANOVA_F_statistic"] = anova_f_statistic
summary["ANOVA_df_between"] = anova_df_between
summary["ANOVA_df_within"] = anova_df_within
summary["ANOVA_P_Value"] = anova_p_value

# Run Tukey HSD to compare the mean luminance across all composition pairs.
tukey = pairwise_tukeyhsd(
    endog=measurements["Luminance_percent_of_100Li_mean"],
    groups=measurements["Li_Co_ratio"],
    alpha=0.05,
)
# Convert the Tukey output table to a DataFrame for selecting baseline contrasts.
tukey_rows = tukey.summary().data
tukey_table = pd.DataFrame(tukey_rows[1:], columns=tukey_rows[0])

base_ratio = RATIOS_TOP_TO_BOTTOM[0]
tukey_p_values = {}
tukey_significant = {}

# Keep adjusted p-values and decisions for comparisons against the 100:0 baseline.
for _, row in tukey_table.iterrows():
    group1 = str(row["group1"])
    group2 = str(row["group2"])
    if base_ratio not in {group1, group2}:
        continue

    ratio = group2 if group1 == base_ratio else group1
    tukey_p_values[ratio] = float(row["p-adj"])
    tukey_significant[ratio] = str(row["reject"]).lower() == "true"

baseline_mean = summary.loc[
    summary["Li_Co_ratio"] == base_ratio,
    "Mean",
].iloc[0]
summary["Tukey_Mean_Difference_vs_100:0"] = summary["Mean"] - baseline_mean
summary["Tukey_Adjusted_P_vs_100:0"] = (
    summary["Li_Co_ratio"].astype(str).map(tukey_p_values)
)
summary["Tukey_Significant_vs_100:0"] = (
    summary["Li_Co_ratio"].astype(str).map(tukey_significant)
)

# Measure the rank association between lithium percentage and normalized luminance.
spearman_rho, spearman_p_value = spearmanr(
    measurements["Li_percent"],
    measurements["Luminance_percent_of_100Li_mean"],
)
summary["Spearman_Rho"] = spearman_rho
summary["Spearman_P_Value"] = spearman_p_value
summary["Spearman_N"] = len(measurements)

summary.to_csv(
    OUTPUT_DIR / "pixel_intensity_summary.csv",
    index=False,
)

# Set x positions and the orange-to-blue palette in composition order.
x = np.arange(len(summary))
bar_colors = ['#ff800e', '#ffc086', '#f7f3ee', '#afcee8', '#5f9ed1']

plt.rcParams['font.size'] = 18 #Used to scale for the paper 10 pt font at 55% reduction
fig, ax = plt.subplots(figsize=(6.3, 5.4))

ax.bar(
    x,
    summary["Mean"],
    yerr=summary["SEM"],
    # capsize=4,
    color=bar_colors,
    edgecolor="black",
    linewidth=0.8,
)

# Add slightly offset raw replicate values so points do not fully overlap.
jitter = np.array([-0.10, 0.00, 0.10])

for index, ratio in enumerate(RATIOS_TOP_TO_BOTTOM):
    values = measurements.loc[
        measurements["Li_Co_ratio"] == ratio,
        "Luminance_percent_of_100Li_mean",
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
ax.set_xticklabels(summary["Li_Co_ratio"])
ax.set_xlabel("Li:Co Ratio")
ax.set_ylabel("Mean Luminance (% of Li mean)")
data_top = float((measurements["Luminance_percent_of_100Li_mean"].max() + summary["SEM"]).max())
ax.set_ylim(0, max(100, data_top + 5))

fig.tight_layout()

# Export high-resolution raster and vector versions of the plot.
for extension in ("png", "pdf", "svg"):
    fig.savefig(
        OUTPUT_DIR / f"pixel_intensity_bargraph.{extension}",
        dpi=600,
        bbox_inches="tight",
    )

plt.close(fig)