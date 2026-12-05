import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Figures 5 and 6 of the thesis, made from aggregated results only (no patient-level data):
#   Figure 5: AUC-ROC of all 10 models over the 50 cross-validation splits
#   Figure 6: confusion matrices of the top model, (a) development set and (b) test set
LR_FILE = "auc_per_split_by_featureset.csv"       # from model_eval_lr.py
RF_FILE = "auc_per_split_by_featureset_rf.csv"    # from model_eval_rf.py
CM_FILE = "top_model_confusion_metrics.csv"       # from error_analysis.py

OUT_AUC = "auc_comparison_all_models.png"
OUT_CM = "confusion_matrices_top_model_thesis.png"
HATCH_ERRORS = "test_only"   # hatch the misclassified cells: "test_only", "both" or "none"

NAMES = {"numeric_tfidf": "TF-IDF", "glove": "GloVe", "word2vec": "Word2Vec",
         "clinicalbert": "ClinicalBERT", "medroberta_nl": "MedRoBERTa.nl"}
LR_C, RF_C = "#404040", "#bdbdbd"          # dark / light grey, also readable in black and white
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
})

# Figure 5: AUC-ROC of all 10 models, ordered by the mean of logistic regression
lr = pd.read_csv(LR_FILE).dropna(subset=["auc"])
rf = pd.read_csv(RF_FILE).dropna(subset=["auc"])
order = lr.groupby("feature_set")["auc"].mean().sort_values(ascending=False).index.tolist()

fig, ax = plt.subplots(figsize=(8.5, 6.8))
for i, fs in enumerate(order):
    for off, data, color in ((-0.19, lr, LR_C), (0.19, rf, RF_C)):
        vals = data.loc[data["feature_set"] == fs, "auc"].values
        y = i + off
        kw = dict(positions=[y], widths=0.32, patch_artist=True, showfliers=True, manage_ticks=False,
                  flierprops=dict(marker="o", ms=3.5, mfc="white", mec="black", mew=0.7),
                  medianprops=dict(color="black" if color == RF_C else "white", lw=1.6),
                  whiskerprops=dict(color="black", lw=0.9), capprops=dict(color="black", lw=0.9),
                  boxprops=dict(facecolor=color, edgecolor="black", lw=0.9))
        try:
            ax.boxplot([vals], orientation="horizontal", **kw)
        except TypeError:
            ax.boxplot([vals], vert=False, **kw)
        ax.plot(vals.mean(), y, marker="D", ms=5, color="white", mec="black", mew=0.9, zorder=3)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([NAMES.get(f, f) for f in order])
ax.set_ylim(len(order) - 0.5, -0.5)
ax.axvline(0.5, color="black", ls=":", lw=1)
ax.set_xlim(0, 1.02)
ax.set_xticks(np.arange(0, 1.01, 0.1))
ax.set_xlabel("AUC-ROC")
ax.set_ylabel("Text representation")
ax.tick_params(length=3)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(facecolor=LR_C, edgecolor="black", label="Logistic regression"),
                   Patch(facecolor=RF_C, edgecolor="black", label="Random forest"),
                   Line2D([], [], marker="D", ls="", mfc="white", mec="black", label="Mean"),
                   Line2D([], [], color="black", ls=":", label="AUC = 0.5")],
          loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=10.5,
          handletextpad=0.4, columnspacing=1.2)
fig.tight_layout()
fig.savefig(OUT_AUC, dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved: {OUT_AUC}")

# Figure 6: confusion matrices of the top model
cm = pd.read_csv(CM_FILE).set_index("set")
panels = [("development_oof", "(a) Development set, cross-validated predictions"),
          ("test", "(b) Held-out test set")]
fig, axes = plt.subplots(2, 1, figsize=(5.2, 9.0))
for ax, (key, title) in zip(axes, panels):
    r = cm.loc[key]
    m = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], dtype=float)
    share = m / m.sum(axis=1, keepdims=True)          # proportion of each true class
    # Grey shade = percentage of the true class (darker = higher); hatching marks the
    # misclassifications.
    ax.imshow(share, cmap="Greys", vmin=0, vmax=1.15)
    for i in range(2):
        for j in range(2):
            hatch_here = (i != j) and (HATCH_ERRORS == "both" or (HATCH_ERRORS == "test_only" and key == "test"))
            if hatch_here:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="//",
                                           edgecolor="#7a7a7a", lw=0, zorder=2))
            dark = share[i, j] > 0.55
            ax.text(j, i, f"{int(m[i, j])}\n({100 * share[i, j]:.0f}%)", ha="center", va="center",
                    fontsize=13, color="white" if dark else "black", linespacing=1.4, zorder=3,
                    bbox=None if not hatch_here else dict(fc=plt.get_cmap("Greys")(share[i, j] / 1.15),
                                                  ec="none", pad=2))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No early death", "Early death"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No early death", "Early death"], rotation=90, va="center")
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_xticks([0.5], minor=True); ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="black", lw=0.8)
    ax.tick_params(which="minor", length=0)
    ax.set_title(f"{title}\n(n = {int(r['n'])}, {int(r['events'])} events)", fontsize=11.5, loc="center")
from matplotlib.patches import Patch
if HATCH_ERRORS != "none":
    fig.legend(handles=[Patch(facecolor="white", edgecolor="#7a7a7a", hatch="//", label="Misclassification")],
               loc="lower center", ncol=1, frameon=False, fontsize=10.5)
fig.tight_layout(h_pad=2.5, rect=(0, 0.04 if HATCH_ERRORS != "none" else 0, 1, 1))
fig.savefig(OUT_CM, dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved: {OUT_CM}")
