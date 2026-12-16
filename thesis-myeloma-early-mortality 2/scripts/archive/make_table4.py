import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment
import pandas as pd
import matplotlib.pyplot as plt

# Table 4: cross-validated AUC-ROC per model (mean, SD, min, max over the 50 splits).
# Uses only the per-split AUC files of model_eval_lr.py and model_eval_rf.py
# (aggregated results, no patient data). Run in the same folder as those files.
EXTRA_COLUMNS = False  # True = also show the median and the number of splits with AUC <= 0.5
FILES = {"LR": "auc_per_split_by_featureset.csv",
         "RF": "auc_per_split_by_featureset_rf.csv"}
NAMES = {"clinicalbert": "ClinicalBERT", "glove": "GloVe", "word2vec": "Word2Vec",
         "medroberta_nl": "MedRoBERTa.nl", "numeric_tfidf": "TF-IDF"}

rows = []
for clf, path in FILES.items():
    d = pd.read_csv(path).dropna(subset=["auc"])
    s = d.groupby("feature_set")["auc"].agg(
        mean="mean", std="std", median="median", min="min", max="max",
        le05=lambda x: int((x <= 0.5).sum()), count="count").reset_index()
    s.insert(0, "Classifier", clf)
    rows.append(s)
t = pd.concat(rows).sort_values("mean", ascending=False)
t["Text representation"] = t["feature_set"].map(NAMES).fillna(t["feature_set"])
t = t.rename(columns={"mean": "Mean", "std": "SD", "median": "Median", "min": "Min",
                      "max": "Max", "le05": "Splits <= 0.5"})
t = t[["Classifier", "Text representation", "Mean", "SD", "Median", "Min", "Max",
       "Splits <= 0.5"]].round(3)
if not EXTRA_COLUMNS:
    t = t.drop(columns=["Median", "Splits <= 0.5"])
print(t.to_string(index=False))

# 1. CSV (e.g. to paste into Word)
t.to_csv("table4_cv_auc.csv", index=False)

# 2. LaTeX table for Overleaf (needs \usepackage{booktabs})
fmt = lambda x: f"{x:.3f}"
lines = [r"\begin{table}[H]", r"\centering",
         r"\caption{Cross-validated AUC-ROC on the development set (50 splits), ordered by mean.}",
         r"\label{tab:cv_auc}",
         r"\begin{tabular}{llrrrrrr}" if EXTRA_COLUMNS else r"\begin{tabular}{llrrrr}", r"\toprule",
         (r"Classifier & Text representation & Mean & SD & Median & Min & Max & Splits $\leq$ 0.5 \\"
          if EXTRA_COLUMNS else r"Classifier & Text representation & Mean & SD & Min & Max \\"),
         r"\midrule"]
for _, r in t.iterrows():
    extra_mid = f" & {fmt(r['Median'])}" if EXTRA_COLUMNS else ""
    extra_end = f" & {int(r['Splits <= 0.5'])}" if EXTRA_COLUMNS else ""
    lines.append(f"{r['Classifier']} & {r['Text representation']} & {fmt(r['Mean'])} & "
                 f"{fmt(r['SD'])}{extra_mid} & {fmt(r['Min'])} & {fmt(r['Max'])}{extra_end} \\\\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\raggedright\footnotesize\textit{Note.} LR = logistic regression; "
          r"RF = random forest. All models include the 18 structured variables."
          + (r" Splits $\leq$ 0.5 = number of the 50 splits with an AUC-ROC of 0.5 or lower."
             if EXTRA_COLUMNS else ""),
          r"\end{table}"]
open("table4_cv_auc.tex", "w").write("\n".join(lines) + "\n")

# 3. PNG in the same style as the other tables
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes",
                                    "Times", "DejaVu Serif"], "font.size": 10.5})
if EXTRA_COLUMNS:
    cols = ["Classifier", "Text representation", "Mean", "SD", "Median", "Min", "Max", "Splits ≤ 0.5"]
    xs = [0.15, 1.2, 3.05, 3.7, 4.35, 5.1, 5.75, 6.4]
    W = 7.6
else:
    cols = ["Classifier", "Text representation", "Mean", "SD", "Min", "Max"]
    xs = [0.15, 1.35, 3.55, 4.25, 4.95, 5.65]
    W = 6.3
rh = 0.32
H = rh * (len(t) + 1) + 1.35
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, H)
y = H - 0.3
ax.text(0.15, y, "Table 4.", fontweight="bold", va="center")
ax.text(0.85, y, "Cross-validated AUC-ROC on the development set (50 splits), ordered by mean.",
        va="center", style="italic")
y -= 0.3
ax.plot([0.15, W - 0.15], [y, y], color="black", lw=1.2)
y -= rh / 2
for x, c in zip(xs, cols):
    ax.text(x, y, c, va="center")
y -= rh / 2
ax.plot([0.15, W - 0.15], [y, y], color="black", lw=0.6)
for _, r in t.iterrows():
    y -= rh / 2
    nums = ("Mean", "SD", "Median", "Min", "Max") if EXTRA_COLUMNS else ("Mean", "SD", "Min", "Max")
    vals = ([r["Classifier"], r["Text representation"]] + [fmt(r[c]) for c in nums]
            + ([str(int(r["Splits <= 0.5"]))] if EXTRA_COLUMNS else []))
    for x, v in zip(xs, vals):
        ax.text(x, y, v, va="center")
    y -= rh / 2
ax.plot([0.15, W - 0.15], [y, y], color="black", lw=1.2)
ax.text(0.15, y - 0.12, "Note. LR = logistic regression; RF = random forest. "
        "All models include the 18 structured variables."
        + ("\nSplits ≤ 0.5 = number of the 50 splits with an AUC-ROC of 0.5 or lower."
           if EXTRA_COLUMNS else ""), va="top", fontsize=9, linespacing=1.4)
fig.savefig("table4_cv_auc.png", dpi=300, facecolor="white")
print("Saved: table4_cv_auc.csv, table4_cv_auc.tex, table4_cv_auc.png")
