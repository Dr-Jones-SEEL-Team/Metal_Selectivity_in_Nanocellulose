#UV Image Pixel-Intensity Analysis Code
#Detects five fluorescent hydrogel regions, normalizes luminance to the 100:0 mean, and summarizes Li:Co comparisons.
#Python packages used: numpy, pandas, scipy, statsmodels, matplotlib, Pillow, scikit-image as applicable.
#Edit the file paths and filenames near the top of the script before running it on your computer.

from pathlib import Path
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.stats import f_oneway, spearmanr
from skimage import color, measure, morphology
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# DATA_DIR = Path("/path/to/uv/images")
DATA_DIR = Path("/Users/aj343/Documents/GitHub/Metal_Selectivity_in_Nanocellulose/UV_Images")
OUTPUT_DIR = DATA_DIR / "pixel_intensity_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# IMAGE_FILES = [
#     "replicate_1.png",
#     "replicate_2.png",
#     "replicate_3.png",
# ]

IMAGE_FILES = [
    "Pixel-Intensity-Image1.jpeg",
    "Pixel-Intensity-Image2.jpeg",
    "Pixel-Intensity-Image3.jpeg",
]

RATIOS_TOP_TO_BOTTOM = ["100:0", "80:20", "50:50", "20:80", "0:100"]

@dataclass
class DetectedGel:
    centroid_y: float
    centroid_x: float
    area: int
    mask: np.ndarray

def luminance_score(rgb: np.ndarray) -> np.ndarray:
    rgb_srgb = rgb.astype(np.float32) / 255.0
    rgb_linear = np.where(
        rgb_srgb <= 0.04045,
        rgb_srgb / 12.92,
        ((rgb_srgb + 0.055) / 1.055) ** 2.4,
    )
    luminance = (
        0.2126 * rgb_linear[..., 0]
        + 0.7152 * rgb_linear[..., 1]
        + 0.0722 * rgb_linear[..., 2]
    )
    return 255.0 * luminance

def cyan_rank_score(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    red = arr[..., 0]
    green = arr[..., 1]
    blue = arr[..., 2]
    return np.clip(0.50 * green + 0.50 * blue - 0.35 * red, 0, 255)

def detect_five_gels(rgb: np.ndarray) -> List[DetectedGel]:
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

    candidate = morphology.remove_small_objects(candidate, min_size=120)
    candidate = morphology.binary_closing(candidate, morphology.disk(4))
    candidate = morphology.binary_dilation(candidate, morphology.disk(2))
    candidate = morphology.remove_small_holes(candidate, area_threshold=150)

    labels = measure.label(candidate)
    regions = measure.regionprops(labels)

    image_height, image_width = candidate.shape
    plausible = []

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

    ranking_image = cyan_rank_score(rgb)
    ranked = []

    for gel in plausible:
        brightness = float(ranking_image[gel.mask].mean())
        center_penalty = abs(gel.centroid_x - image_width / 2) / image_width
        ranking_score = brightness - 60.0 * center_penalty
        ranked.append((ranking_score, gel))

    selected = [
        gel for _, gel in sorted(ranked, key=lambda item: item[0], reverse=True)[:5]
    ]
    selected.sort(key=lambda gel: gel.centroid_y)
    return selected

def save_qc_overlay(rgb, gels, output_file):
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

for replicate, filename in enumerate(IMAGE_FILES, start=1):
    rgb = np.asarray(Image.open(DATA_DIR / filename).convert("RGB"))
    gels = detect_five_gels(rgb)
    luminance_image = luminance_score(rgb)

    save_qc_overlay(
        rgb,
        gels,
        OUTPUT_DIR / f"segmentation_qc_replicate_{replicate}.png",
    )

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

summary = (
    measurements.groupby("Li_Co_ratio", as_index=False)
    .agg(
        Mean=("Luminance_percent_of_100Li_mean", "mean"),
        SD=("Luminance_percent_of_100Li_mean", "std"),
        SEM=("Luminance_percent_of_100Li_mean", "sem"),
        N=("Luminance_percent_of_100Li_mean", "count"),
    )
)

summary["Li_Co_ratio"] = pd.Categorical(
    summary["Li_Co_ratio"],
    categories=RATIOS_TOP_TO_BOTTOM,
    ordered=True,
)

summary = summary.sort_values("Li_Co_ratio").reset_index(drop=True)

groups = [
    measurements.loc[
        measurements["Li_Co_ratio"] == ratio,
        "Luminance_percent_of_100Li_mean",
    ].to_numpy()
    for ratio in RATIOS_TOP_TO_BOTTOM
]
anova_f_statistic, anova_p_value = f_oneway(*groups)
anova_df_between = len(groups) - 1
anova_df_within = sum(len(group) for group in groups) - len(groups)
summary["ANOVA_F_statistic"] = anova_f_statistic
summary["ANOVA_df_between"] = anova_df_between
summary["ANOVA_df_within"] = anova_df_within
summary["ANOVA_P_Value"] = anova_p_value

tukey = pairwise_tukeyhsd(
    endog=measurements["Luminance_percent_of_100Li_mean"],
    groups=measurements["Li_Co_ratio"],
    alpha=0.05,
)
tukey_rows = tukey.summary().data
tukey_table = pd.DataFrame(tukey_rows[1:], columns=tukey_rows[0])

base_ratio = RATIOS_TOP_TO_BOTTOM[0]
tukey_p_values = {}
tukey_significant = {}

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

x = np.arange(len(summary))
# color_scale = LinearSegmentedColormap.from_list(
#     "orange_to_blue",
#     ["#FF800E", "#5F9ED1"],
# )
# bar_colors = [color_scale(value) for value in np.linspace(0, 1, len(x))]
bar_colors = ['#ff800e', '#ffc086', '#f7f3ee', '#afcee8', '#5f9ed1']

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
ax.set_xticklabels(summary["Li_Co_ratio"], fontweight="bold")
ax.set_xlabel("Li:Co Ratio", fontweight="bold")
ax.set_ylabel("Mean Luminance (% of 100:0 mean)", fontweight="bold")
# ax.set_title(
#     f"One-way ANOVA: F({anova_df_between}, {anova_df_within}) = "
#     f"{anova_f_statistic:.2f}, p = {anova_p_value:.3g}\n"
#     f"Spearman rho = {spearman_rho:.2f}, p = {spearman_p_value:.3g}, "
#     f"n = {len(measurements)}",
#     fontsize=9,
# )
data_top = float((summary["Mean"] + summary["SEM"]).max())
ax.set_ylim(0, max(100, data_top + 5))

for tick in ax.get_yticklabels():
    tick.set_fontweight("bold")

fig.tight_layout()

for extension in ("png", "pdf", "svg"):
    fig.savefig(
        OUTPUT_DIR / f"pixel_intensity_bargraph.{extension}",
        dpi=600,
        bbox_inches="tight",
    )

plt.close(fig)