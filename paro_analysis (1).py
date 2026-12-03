"""
Data Science Project: Rainfall and Temperature Analysis, Paro (2011-2025)
Grade 11 - Technology Learning Experience

Data: yearly values calculated from "Met Data.xlsx" (sheet "Paro").
Units are not labelled in the file, so they are called "spreadsheet units".
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Folder for saved charts (created next to this script, so it works from any location)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)
SHOW_CHARTS = True   # set to False if you only want the saved image files


def line(title=""):
    print("\n" + "=" * 70)
    if title:
        print(title)
        print("=" * 70)


# ---------------------------------------------------------------- 1. DATA
df = pd.DataFrame({
    "year": list(range(2011, 2026)),
    "rain": [544.5, 507.6, 492.9, 555.6, 625.1, 697.8, 389.7, 313.0,
             423.0, 472.7, 550.9, 403.1, 376.6, 461.3, 587.0],
    "tmax": [19.22, 19.39, 19.68, 19.61, 19.33, 19.79, 20.19, 19.79,
             19.66, 19.00, 19.52, 19.84, 20.47, 20.10, 20.15],
    "tmin": [6.84, 5.61, 6.23, 6.15, 6.18, 6.63, 6.13, 5.81,
             6.28, 6.39, 7.07, 6.15, 5.94, 6.47, 6.77],
})

# Seasonal averages (taken from the monthly data in the earlier report)
seasons = pd.DataFrame({
    "season": ["Winter/dry (Dec-Feb)", "Pre-monsoon (Mar-May)",
               "Monsoon (Jun-Sep)", "Post-monsoon (Oct-Nov)"],
    "y2011_15": [31.3, 106.3, 380.9, 26.6],
    "y2021_25": [5.8, 76.5, 321.5, 71.9],
})
seasons["change_pct"] = (seasons["y2021_25"] - seasons["y2011_15"]) / seasons["y2011_15"] * 100

line("1. DATA CHECK")
print(df.to_string(index=False))
print("\nMissing values:", int(df.isna().sum().sum()))

# ---------------------------------------------------------------- 2. DESCRIPTIVE STATISTICS
line("2. DESCRIPTIVE STATISTICS (2011-2025)")
desc = df[["rain", "tmax", "tmin"]].agg(["mean", "median", "std", "min", "max"]).T
desc["cv_pct"] = desc["std"] / desc["mean"] * 100
print(desc.round(2).to_string())
wet = df.loc[df["rain"].idxmax()]
dry = df.loc[df["rain"].idxmin()]
print(f"\nWettest year: {int(wet['year'])} ({wet['rain']:.1f})")
print(f"Driest year:  {int(dry['year'])} ({dry['rain']:.1f})")

# ---------------------------------------------------------------- 3. ANOMALIES AND YEAR CLASSES
mean_rain, sd_rain = df["rain"].mean(), df["rain"].std()
df["z"] = (df["rain"] - mean_rain) / sd_rain
df["class"] = np.where(df["z"] >= 0.5, "Wet", np.where(df["z"] <= -0.5, "Dry", "Normal"))
df["roll3"] = df["rain"].rolling(3, center=True).mean()

q1, q3 = df["rain"].quantile([0.25, 0.75])
iqr = q3 - q1
outliers = df[(df["rain"] < q1 - 1.5 * iqr) | (df["rain"] > q3 + 1.5 * iqr)]["year"].tolist()

line("3. WET / DRY YEARS (z-score: >= 0.5 wet, <= -0.5 dry)")
print(df[["year", "rain", "z", "class", "roll3"]].round(2).to_string(index=False))
print("\nCounts:", df["class"].value_counts().to_dict())
print("Outliers (1.5 x IQR rule):", outliers if outliers else "none")

# ---------------------------------------------------------------- 4. TREND ANALYSIS
lr = stats.linregress(df["year"], df["rain"])
tau, p_tau = stats.kendalltau(df["year"], df["rain"])

rng = np.random.default_rng(42)
years, rains = df["year"].values, df["rain"].values
boot = []
for _ in range(5000):
    idx = rng.integers(0, len(df), len(df))
    boot.append(stats.linregress(years[idx], rains[idx]).slope)
ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

lt = stats.linregress(df["year"], df["tmax"])
ln = stats.linregress(df["year"], df["tmin"])

line("4. TREND TESTS")
print(f"Rainfall linear regression: slope = {lr.slope:.2f} units/year, r = {lr.rvalue:.2f}, "
      f"R2 = {lr.rvalue**2:.3f}, p = {lr.pvalue:.3f}")
print(f"Rainfall Kendall tau:       tau = {tau:.2f}, p = {p_tau:.3f}")
print(f"Bootstrap 95% CI of slope:  {ci_low:.1f} to {ci_high:.1f} units/year")
print(f"Max temperature:            slope = {lt.slope:.3f}/year, p = {lt.pvalue:.3f}  "
      f"(about {lt.slope * 14:.2f} rise over 14 years)")
print(f"Min temperature:            slope = {ln.slope:.3f}/year, p = {ln.pvalue:.3f}")

# ---------------------------------------------------------------- 5. EARLY vs RECENT
early = df[df["year"] <= 2015]["rain"]
recent = df[df["year"] >= 2021]["rain"]
welch = stats.ttest_ind(early, recent, equal_var=False)
mwu = stats.mannwhitneyu(early, recent, alternative="two-sided")
pooled = np.sqrt((early.var() + recent.var()) / 2)
cohen_d = (early.mean() - recent.mean()) / pooled

line("5. EARLY (2011-2015) vs RECENT (2021-2025)")
print(f"Early mean:  {early.mean():.1f}")
print(f"Recent mean: {recent.mean():.1f}")
print(f"Change:      {(recent.mean() - early.mean()) / early.mean() * 100:.1f}%")
print(f"Welch t-test:   p = {welch.pvalue:.3f}")
print(f"Mann-Whitney U: p = {mwu.pvalue:.3f}")
print(f"Cohen's d:      {cohen_d:.2f}")
print("\nSeasonal averages:")
print(seasons.round(1).to_string(index=False))

# ---------------------------------------------------------------- 6. CORRELATIONS
pear_max = stats.pearsonr(df["rain"], df["tmax"])
spear_max = stats.spearmanr(df["rain"], df["tmax"])
pear_min = stats.pearsonr(df["rain"], df["tmin"])

line("6. CORRELATIONS")
print(df[["rain", "tmax", "tmin"]].corr().round(2).to_string())
print(f"\nRain vs max temp: Pearson r = {pear_max[0]:.2f} (p = {pear_max[1]:.3f}), "
      f"Spearman rho = {spear_max[0]:.2f} (p = {spear_max[1]:.3f})")
print(f"Rain vs min temp: Pearson r = {pear_min[0]:.2f} (p = {pear_min[1]:.3f})")

# ---------------------------------------------------------------- 7. CHARTS
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=200)


# Chart 1: annual rainfall, moving average, trend
fig1, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(df["year"], df["rain"], "o-", color="#1f77b4", label="Annual rainfall")
ax.plot(df["year"], df["roll3"], "-", lw=3, alpha=0.6, color="#2ca02c", label="3-year moving average")
ax.plot(df["year"], lr.slope * df["year"] + lr.intercept, "--", color="#ff7f0e", label="Linear trend")
ax.axhline(mean_rain, color="gray", lw=1, ls=":")
ax.set_title("Annual rainfall in Paro, 2011-2025")
ax.set_xlabel("Year")
ax.set_ylabel("Rainfall (spreadsheet units)")
ax.legend(fontsize=8)
finish(fig1, "f1_annual_rainfall.png")

# Chart 2: anomalies
fig2, ax = plt.subplots(figsize=(7, 3.4))
colours = df["class"].map({"Wet": "#1f77b4", "Dry": "#d62728", "Normal": "#999999"})
ax.bar(df["year"], df["z"], color=colours)
ax.axhline(0, color="k", lw=0.8)
ax.axhline(0.5, ls=":", color="gray")
ax.axhline(-0.5, ls=":", color="gray")
ax.set_title("Rainfall anomalies (blue = wet, red = dry, grey = normal)")
ax.set_xlabel("Year")
ax.set_ylabel("Standardised anomaly (z-score)")
finish(fig2, "f2_anomalies.png")

# Chart 3: early vs recent boxplot (works on old and new matplotlib versions)
fig3, ax = plt.subplots(figsize=(5, 3.6))
names = ["2011-2015", "2021-2025"]
try:
    ax.boxplot([early, recent], tick_labels=names, showmeans=True)
except TypeError:
    ax.boxplot([early, recent], labels=names, showmeans=True)
for i, vals in enumerate([early, recent], 1):
    ax.scatter([i] * len(vals), vals, color="k", s=14, zorder=3)
ax.set_title("Early vs recent rainfall")
ax.set_ylabel("Annual rainfall (units)")
finish(fig3, "f3_early_vs_recent.png")

# Chart 4: temperature trend and rain vs max temperature
fig4, axs = plt.subplots(1, 2, figsize=(7.4, 3.4))
axs[0].plot(df["year"], df["tmax"], "o-", color="#d62728")
axs[0].plot(df["year"], lt.slope * df["year"] + lt.intercept, "--", color="gray")
axs[0].set_title("Max temperature trend", fontsize=10)
axs[0].set_xlabel("Year")
axs[0].set_ylabel("Temperature (units)")
axs[1].scatter(df["tmax"], df["rain"], color="#9467bd")
slope, intercept = np.polyfit(df["tmax"], df["rain"], 1)
xs = np.linspace(df["tmax"].min(), df["tmax"].max(), 10)
axs[1].plot(xs, slope * xs + intercept, "--", color="gray")
axs[1].set_title("Rainfall vs max temperature", fontsize=10)
axs[1].set_xlabel("Max temperature")
axs[1].set_ylabel("Rainfall")
finish(fig4, "f4_temperature.png")

# Chart 5: seasonal comparison
fig5, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(seasons))
w = 0.36
ax.bar(x - w / 2, seasons["y2011_15"], w, label="2011-2015")
ax.bar(x + w / 2, seasons["y2021_25"], w, label="2021-2025")
ax.set_xticks(x)
ax.set_xticklabels([s.replace(" (", "\n(") for s in seasons["season"]], fontsize=8)
ax.set_title("Average seasonal rainfall")
ax.set_ylabel("Rainfall (spreadsheet units)")
ax.legend()
finish(fig5, "f5_seasons.png")

line("DONE")
print(f"Charts saved in: {FIG_DIR}")

if SHOW_CHARTS:
    plt.show()

