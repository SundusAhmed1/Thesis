import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DATA_FILE = "data_with_mortality_label.csv"
DIAG_YEAR_COL = "diagy"
DEATH_YEAR_COL = "year deceased"
DECEASED_COL = "is_deceased"
EVENT_COL = "event_within_window"
WINDOW_YEARS = 2                              # event = died by 31 Dec of the year after diagnosis
OUT_PNG = "eda_max_survival_histogram.png"   # Figure 2
OUT_CSV = "theoretical_max_survival_counts.csv"

DARK, LIGHT = "#404040", "#bdbdbd"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 12, "axes.edgecolor": "black", "axes.linewidth": 0.8})

df = pd.read_csv(DATA_FILE)

diag = pd.to_numeric(df[DIAG_YEAR_COL], errors="coerce")
death = pd.to_numeric(df[DEATH_YEAR_COL], errors="coerce")
deceased = df[DECEASED_COL].astype(str).str.lower().eq("true")

print(f"Patients: {len(df)}  |  deceased: {deceased.sum()}  |  alive/censored: {(~deceased).sum()}")

# Deceased patients without a valid diagnosis or death year are excluded from the figure
d = pd.DataFrame({"diag": diag[deceased], "death": death[deceased], "event": df.loc[deceased, EVENT_COL]})
missing = d["diag"].isna() | d["death"].isna()
invalid = (~missing) & (d["death"] < d["diag"])
if missing.any():
    print(f"WARNING: {missing.sum()} deceased patients lack a diagnosis year or death year -- excluded.")
if invalid.any():
    print(f"WARNING: {invalid.sum()} deceased patients have a death year BEFORE the diagnosis year -- excluded.")
n_excluded = int((missing | invalid).sum())
d = d[~missing & ~invalid].copy()

# Survival bounds in years
# Only the calendar YEAR of diagnosis (Yd) and of death (Yo) is known.
#   longest possible survival:  diagnosed 1 Jan Yd, died 31 Dec Yo -> Yo - Yd + 1 years
#   shortest possible survival: diagnosed 31 Dec Yd, died 1 Jan Yo -> Yo - Yd - 1 years (>= 0)
d["max_years"] = (d["death"] - d["diag"] + 1).astype(int)
d["min_years"] = (d["death"] - d["diag"] - 1).clip(lower=0).astype(int)
d["in_window"] = d["max_years"] <= WINDOW_YEARS

# Check: this definition must give the same events as the label used for modelling
mismatch = (d["in_window"].astype(int) != d["event"].astype(int)).sum()
print(f"Deceased patients plotted: {len(d)}  |  event window (max ≤ {WINDOW_YEARS} years): {int(d['in_window'].sum())}")
print(f"Rows where this definition disagrees with {EVENT_COL}: {mismatch} (should be 0)")

years = np.arange(1, d["max_years"].max() + 1)
counts = d["max_years"].value_counts().reindex(years, fill_value=0)
table = pd.DataFrame({
    "max_survival_years": years,
    "shortest_possible_years": np.clip(years - 2, 0, None),
    "n_deceased": counts.values,
    "in_event_window": years <= WINDOW_YEARS,
})
print("\n" + table.to_string(index=False))
table.to_csv(OUT_CSV, index=False)

# Histogram: one bar per year; early death dark grey, later death light grey
fig, ax = plt.subplots(figsize=(8, 4.8))
colors = [DARK if y <= WINDOW_YEARS else LIGHT for y in years]
ax.bar(years, counts.values, width=0.75, color=colors, edgecolor="black", linewidth=0.6, zorder=2)
for x, n in zip(years, counts.values):
    if n > 0:
        ax.text(x, n + max(counts.values) * 0.015, str(int(n)), ha="center", va="bottom", fontsize=10)

ax.axvline(WINDOW_YEARS + 0.5, color="black", linestyle=":", linewidth=1, zorder=1)
ax.set_xticks(years)
ax.set_xlim(0.4, years.max() + 0.6)
ax.set_ylim(0, max(counts.values) * 1.15)
ax.set_xlabel("Theoretical maximum survival (years)")
ax.set_ylabel("Deceased patients")
ax.tick_params(length=3)
ax.legend(handles=[
    Patch(facecolor=DARK, edgecolor="black", label=f"Early death (maximum ≤ {WINDOW_YEARS} years)"),
    Patch(facecolor=LIGHT, edgecolor="black", label=f"Later death (maximum > {WINDOW_YEARS} years)"),
], loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=10.5)

fig.tight_layout()
fig.savefig(OUT_PNG, dpi=300, facecolor="white")
plt.close(fig)

excl = f"; {n_excluded} without a valid year excluded" if n_excluded else ""
print(f"\nFor the caption: n = {len(d)} deceased patients{excl}.")
print(f"Saved: {OUT_PNG}, {OUT_CSV}")
