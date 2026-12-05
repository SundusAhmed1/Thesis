import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Everything written to disk is aggregated (counts, %, medians); no patient-level data.
DATA_FILE = "data_with_mortality_label.csv"
EVENT_COL = "event_within_window"
SEX_COL = "gender"
AGE_COL = "age"
TEXT_COL = "combined_text"

BINARY_COLS = {
    "bsymp": "B symptoms (any)",
    "bsymp_fever": "Fever",
    "bsymp_nightsweats": "Night sweats",
    "bsymp_weightloss": "Weight loss",
    "crab_c": "Hypercalcaemia (C)",
    "crab_r": "Renal insufficiency (R)",
    "crab_a": "Anaemia (A)",
    "crab_b": "Bone lesions (B)",
    "ctkahler": "CT for myeloma",
    "ctkahler_blesions": "Bone lesions on CT",
}
NUMERIC_COLS = {
    "whoscore": "WHO performance score",
    "plasmacelperc_bm": "Plasma cells bone marrow (%)",
    "plasmacelperc_per": "Plasma cells peripheral blood (%)",
    "mprotein": "M-protein",
    "vlk_kappa": "Free light chain kappa (mg/L)",
    "vlk_lam": "Free light chain lambda (mg/L)",
    "vlkratio": "Free light chain ratio",
}
OTHER_MISSING_COLS = ["mprotein_comment", "iftper_report", "iftliq_report",
                      "mmcomment", "diagfree", "cytogen", "treatment_freetext"]
SENTINELS = [-99, -9, -95, -98]       # "not done" codes -> missing

OUT_TABLE = "eda_table_by_outcome.csv"
OUT_MISSING = "eda_missing_values.csv"
OUT_FIG_BINARY = "eda_binary_by_outcome.png"
OUT_FIG_NUMERIC = "eda_numeric_by_outcome.png"

EVENT_C, OTHER_C = "#2a78d6", "#c3c2b7"
INK, INK_2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
plt.rcParams.update({"font.size": 12})

df = pd.read_csv(DATA_FILE)
df.columns = [c.replace("﻿", "").strip().strip('"') for c in df.columns]
event = pd.to_numeric(df[EVENT_COL], errors="coerce").fillna(0).astype(int).eq(1)
groups = {"Early death": event, "No early death": ~event, "Total": pd.Series(True, index=df.index)}
print(f"Patients: {len(df)} | early death: {event.sum()} | no early death: {(~event).sum()}")


def num(col):
    s = pd.to_numeric(df[col], errors="coerce")
    return s.where(~s.isin(SENTINELS))


def n_pct(mask_yes, mask_known, g):
    yes, known = int((mask_yes & g).sum()), int((mask_known & g).sum())
    return f"{yes} ({100 * yes / known:.0f}%)" if known else "-", yes, known


def med_iqr(s, g):
    x = s[g].dropna()
    if x.empty:
        return "-"
    q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
    return f"{q2:.1f} ({q1:.1f}-{q3:.1f})"


rows = []
def add(label, values, note=""):
    rows.append({"Characteristic": label, **values, "Note": note})


add("Patients, n", {k: str(int(g.sum())) for k, g in groups.items()})

if AGE_COL in df.columns:
    age = num(AGE_COL)
    add("Age at diagnosis, median (IQR)", {k: med_iqr(age, g) for k, g in groups.items()})
    for lab, lo, hi in [("<65", 0, 65), ("65-74", 65, 75), ("75+", 75, 200)]:
        m = (age >= lo) & (age < hi)
        add(f"  Age {lab}, n (%)", {k: n_pct(m, age.notna(), g)[0] for k, g in groups.items()})
if SEX_COL in df.columns:
    sex = df[SEX_COL].astype(str).str.strip().str.lower()
    male = sex.str.startswith(("m", "man"))
    known = sex.str.startswith(("m", "v", "f", "w"))
    female = known & ~male
    add("Sex, n (%)", {k: "" for k in groups})
    add("  Male", {k: n_pct(male, known, g)[0] for k, g in groups.items()})
    add("  Female", {k: n_pct(female, known, g)[0] for k, g in groups.items()})

# Binary findings: percentage among the patients in whom the item was assessed
for col, lab in BINARY_COLS.items():
    if col not in df.columns:
        continue
    s = num(col)
    add(f"{lab}, n (%)", {k: n_pct(s.eq(1), s.notna(), g)[0] for k, g in groups.items()},
        note=f"assessed in {int(s.notna().sum())}")

for col, lab in NUMERIC_COLS.items():
    if col not in df.columns:
        continue
    s = num(col)
    add(f"{lab}, median (IQR)", {k: med_iqr(s, g) for k, g in groups.items()},
        note=f"available in {int(s.notna().sum())}")
    if col == "whoscore":
        add("  WHO score >= 2, n (%)", {k: n_pct(s.ge(2), s.notna(), g)[0] for k, g in groups.items()})

if TEXT_COL in df.columns:
    words = df[TEXT_COL].fillna("").astype(str).str.split().str.len()
    add("Free text length, words, median (IQR)", {k: med_iqr(words, g) for k, g in groups.items()})

table = pd.DataFrame(rows)

# Missing or "not done" values per variable (Table A1)
miss_rows = []
for col in list(BINARY_COLS) + list(NUMERIC_COLS) + OTHER_MISSING_COLS:
    if col not in df.columns:
        continue
    raw = df[col]
    if col in BINARY_COLS or col in NUMERIC_COLS:
        missing = num(col).isna()
    else:
        missing = raw.isna() | raw.astype(str).str.strip().isin(["", "nan", "-9", "-99"])
    miss_rows.append({"Variable": col, "Missing or not done, n": int(missing.sum()),
                      "Missing or not done, %": round(100 * missing.mean(), 1)})
missing_table = pd.DataFrame(miss_rows).sort_values("Missing or not done, %", ascending=False)

table.to_csv(OUT_TABLE, index=False)
missing_table.to_csv(OUT_MISSING, index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 40)
print("\n" + table.to_string(index=False))
print("\n" + missing_table.to_string(index=False))


# A box plot is only drawn when both groups have at least MIN_N values: smaller groups
# say little about a distribution and could identify individual patients.
MIN_N = 5
DARK, LIGHT = "#404040", "#bdbdbd"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "axes.edgecolor": "black", "axes.linewidth": 0.8})

# Figure 3: binary characteristics by outcome group
bin_items = [(lab, num(c)) for c, lab in BINARY_COLS.items() if c in df.columns]
if AGE_COL in df.columns:
    bin_items.append(("Age 75+", age.ge(75).astype(float).where(age.notna())))
if SEX_COL in df.columns:
    bin_items.append(("Male", male.astype(float).where(known)))
    bin_items.append(("Female", female.astype(float).where(known)))
if "whoscore" in df.columns:
    w = num("whoscore")
    bin_items.append(("WHO score \u2265 2", w.ge(2).astype(float).where(w.notna())))

fig, ax = plt.subplots(figsize=(8, 0.5 * len(bin_items) + 1.4))
y = np.arange(len(bin_items))
h = 0.38
for off, (gname, g, color) in zip((-h / 2, h / 2), [("Early death", event, DARK), ("No early death", ~event, LIGHT)]):
    pct = [100 * s[g].eq(1).sum() / s[g].notna().sum() if s[g].notna().sum() else np.nan for _, s in bin_items]
    ax.barh(y + off, pct, height=h - 0.04, color=color, edgecolor="black", lw=0.6,
            label=f"{gname} (n = {int(g.sum())})", zorder=2)
    for yi, p in zip(y + off, pct):
        if not np.isnan(p):
            ax.text(p + 1, yi, f"{p:.0f}%", va="center", fontsize=9.5)
ax.set_yticks(y)
ax.set_yticklabels([lab for lab, _ in bin_items])
ax.set_ylim(len(bin_items) - 0.5, -0.5)
ax.set_xlim(0, 110)
ax.set_xticks(range(0, 101, 20))
ax.set_xlabel("Patients with the characteristic (%)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(OUT_FIG_BINARY, dpi=300, facecolor="white", bbox_inches="tight")
plt.close(fig)

# Figure 4: numeric variables by outcome group (box plots without individual points)
num_items = []
if AGE_COL in df.columns:
    num_items.append(("Age at diagnosis (years)", age, False))
for col, lab in NUMERIC_COLS.items():
    if col in df.columns and col != "whoscore":
        num_items.append((lab, num(col), col in ("vlk_kappa", "vlk_lam", "vlkratio")))
if TEXT_COL in df.columns:
    num_items.append(("Free text length (words)", words.astype(float), False))

kept, skipped = [], []
for lab, s, logscale in num_items:
    n_ev, n_no = s[event].notna().sum(), s[~event].notna().sum()
    (kept if min(n_ev, n_no) >= MIN_N else skipped).append((lab, s, logscale, n_ev, n_no))
for lab, _, _, n_ev, n_no in skipped:
    print(f"Not plotted (fewer than {MIN_N} values in a group): {lab} -- early death n = {n_ev}, "
          f"no early death n = {n_no}")

letters = "abcdefghij"
ncols = 2
nrows = int(np.ceil(len(kept) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(8.5, 2.3 * nrows + 0.6), squeeze=False)
for k, (ax, (lab, s, logscale, n_ev, n_no)) in enumerate(zip(axes.ravel(), kept)):
    data = [s[event].dropna(), s[~event].dropna()]
    if logscale:
        data = [d[d > 0] for d in data]
    kw = dict(widths=0.55, patch_artist=True, showfliers=False,
              medianprops={"color": "black", "linewidth": 1.5},
              whiskerprops={"lw": 0.9}, capprops={"lw": 0.9})
    try:
        bp = ax.boxplot(data, orientation="horizontal", **kw)
    except TypeError:
        bp = ax.boxplot(data, vert=False, **kw)
    for patch, color in zip(bp["boxes"], (DARK, LIGHT)):
        patch.set(facecolor=color, edgecolor="black", lw=0.9)
    bp["medians"][0].set_color("white")
    ax.set_yticks([1, 2])
    ax.set_yticklabels([f"Early death\n(n = {len(data[0])})", f"No early death\n(n = {len(data[1])})"],
                       fontsize=9.5)
    ax.set_ylim(2.6, 0.4)
    if logscale:
        ax.set_xscale("log")
    ax.set_title(f"({letters[k]}) {lab}", loc="left", fontsize=11)
for ax in axes.ravel()[len(kept):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT_FIG_NUMERIC, dpi=300, facecolor="white", bbox_inches="tight")
plt.close(fig)

print("\nSaved in", os.getcwd())
for f in (OUT_TABLE, OUT_MISSING, OUT_FIG_BINARY, OUT_FIG_NUMERIC):
    print("  ", f, "OK" if os.path.exists(f) else "MISSING")
