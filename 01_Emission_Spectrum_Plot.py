Emission Spectrum Plotting Code
<style>
body { font-family: Arial, Helvetica, sans-serif; margin: 40px; line-height: 1.5; color: #222; }
h1, h2 { color: #1f3b5b; }
code, pre { font-family: Consolas, "Courier New", monospace; }
pre { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 8px; padding: 18px; overflow-x: auto; white-space: pre; }
.note { background: #fff8c5; border-left: 4px solid #d4a72c; padding: 12px 16px; margin: 18px 0; }
.meta { color: #555; font-size: 0.95rem; }
a { color: #0969da; }
</style>
</head>
<body>
<h1>Emission Spectrum Plotting Code</h1>
<p>Reads replicate fluorometer CSV files, calculates mean ± SD spectra, and exports publication-quality emission plots.</p>
<p class="meta">Python packages used: numpy, pandas, scipy, statsmodels, matplotlib, Pillow, scikit-image as applicable.</p>
<div class="note">Edit the file paths and filenames near the top of the script before running it on your computer.</div>
<pre><code>from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(&quot;/path/to/your/data&quot;)
OUTPUT_DIR = DATA_DIR / &quot;emission_spectrum_outputs&quot;
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = [&quot;Control&quot;, &quot;Li&quot;, &quot;Mn&quot;, &quot;Ni&quot;, &quot;Co&quot;]

FILES = {
    &quot;Control&quot;: [&quot;control_rep1.csv&quot;, &quot;control_rep2.csv&quot;, &quot;control_rep3.csv&quot;],
    &quot;Li&quot;: [&quot;li_rep1.csv&quot;, &quot;li_rep2.csv&quot;, &quot;li_rep3.csv&quot;],
    &quot;Mn&quot;: [&quot;mn_rep1.csv&quot;, &quot;mn_rep2.csv&quot;, &quot;mn_rep3.csv&quot;],
    &quot;Ni&quot;: [&quot;ni_rep1.csv&quot;, &quot;ni_rep2.csv&quot;, &quot;ni_rep3.csv&quot;],
    &quot;Co&quot;: [&quot;co_rep1.csv&quot;, &quot;co_rep2.csv&quot;, &quot;co_rep3.csv&quot;],
}

def read_edinburgh_csv(path: Path) -&gt; pd.DataFrame:
    raw = pd.read_csv(path, header=None, dtype=str, encoding_errors=&quot;replace&quot;)
    wavelength = pd.to_numeric(raw.iloc[:, 0], errors=&quot;coerce&quot;)
    intensity = pd.to_numeric(raw.iloc[:, 1], errors=&quot;coerce&quot;)
    keep = wavelength.notna() &amp; intensity.notna()

    return (
        pd.DataFrame({
            &quot;Wavelength_nm&quot;: wavelength[keep].astype(float),
            &quot;Intensity_au&quot;: intensity[keep].astype(float),
        })
        .sort_values(&quot;Wavelength_nm&quot;)
        .drop_duplicates(&quot;Wavelength_nm&quot;)
        .reset_index(drop=True)
    )

records = []

for condition in GROUP_ORDER:
    for replicate, filename in enumerate(FILES[condition], start=1):
        scan = read_edinburgh_csv(DATA_DIR / filename)
        scan[&quot;Condition&quot;] = condition
        scan[&quot;Replicate&quot;] = replicate
        records.append(scan)

all_data = pd.concat(records, ignore_index=True)

summary = (
    all_data.groupby([&quot;Condition&quot;, &quot;Wavelength_nm&quot;], as_index=False)
    .agg(
        Mean_Intensity_au=(&quot;Intensity_au&quot;, &quot;mean&quot;),
        SD_Intensity_au=(&quot;Intensity_au&quot;, &quot;std&quot;),
        N=(&quot;Intensity_au&quot;, &quot;count&quot;),
    )
)

fig, ax = plt.subplots(figsize=(7.2, 5.4))

for condition in GROUP_ORDER:
    d = summary[summary[&quot;Condition&quot;] == condition].sort_values(&quot;Wavelength_nm&quot;)
    x = d[&quot;Wavelength_nm&quot;].to_numpy()
    mean = d[&quot;Mean_Intensity_au&quot;].to_numpy()
    sd = d[&quot;SD_Intensity_au&quot;].fillna(0).to_numpy()

    line = ax.plot(x, mean, linewidth=2, label=condition)[0]
    ax.fill_between(
        x,
        mean - sd,
        mean + sd,
        color=line.get_color(),
        alpha=0.20,
        linewidth=0,
    )

ax.set_xlabel(&quot;Emission Wavelength (nm)&quot;, fontweight=&quot;bold&quot;)
ax.set_ylabel(&quot;Fluorescence Intensity (a.u.)&quot;, fontweight=&quot;bold&quot;)
ax.legend(frameon=False, prop={&quot;weight&quot;: &quot;bold&quot;})

for tick in ax.get_xticklabels() + ax.get_yticklabels():
    tick.set_fontweight(&quot;bold&quot;)

ax.yaxis.get_offset_text().set_fontweight(&quot;bold&quot;)
fig.tight_layout()

for extension in (&quot;png&quot;, &quot;pdf&quot;, &quot;svg&quot;):
    fig.savefig(
        OUTPUT_DIR / f&quot;metal_dependent_fluorescence.{extension}&quot;,
        dpi=600,
        bbox_inches=&quot;tight&quot;,
    )

summary.to_csv(OUTPUT_DIR / &quot;emission_spectrum_summary.csv&quot;, index=False)
plt.close(fig)
</code></pre>
</body>
</html>
