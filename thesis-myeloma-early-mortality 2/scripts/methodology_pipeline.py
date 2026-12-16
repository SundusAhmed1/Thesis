import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Methodology flowchart (Figure 1). Self-made figure; no data needed to run.
OUT = "methodology_pipeline.png"

INK, INK_2, MUTED = "#1a1a1a", "#3d3d3a", "#8a8a85"

# Colour scheme used in the thesis: "tealcoral" (alternatives: "teal", "grey", "blue", "pastel")
PALETTE = "tealcoral"
PALETTES = {   # box type: (fill colour, edge colour)
    "grey": {"data": ("#f2f2f2", "#404040"), "split": ("#e0e0e0", "#404040"),
             "main": ("#cfcfcf", "#262626"), "sens": ("#ffffff", "#262626"),
             "cv": ("#ffffff", "#262626"), "eval": ("#ebebeb", "#404040")},
    "blue": {"data": ("#eef4fb", "#4f7cb3"), "split": ("#dce8f6", "#3f6da6"),
             "main": ("#c6d9f0", "#2f5c94"), "sens": ("#ffffff", "#2f5c94"),
             "cv": ("#ffffff", "#1f3f6b"), "eval": ("#e6eef8", "#3f6da6")},
    "teal": {"data": ("#e8f4f2", "#3e8a80"), "split": ("#d3ebe7", "#2f7a70"),
             "main": ("#b9dfd8", "#1f6158"), "sens": ("#ffffff", "#1f6158"),
             "cv": ("#ffffff", "#17463f"), "eval": ("#e0f0ed", "#2f7a70")},
    "tealcoral": {"data": ("#e6f0f5", "#4a7a96"), "split": ("#e3f1ee", "#3c8577"),
                  "main": ("#c8e6df", "#2b6b5f"), "sens": ("#ffffff", "#2b6b5f"),
                  "cv": ("#ffffff", "#24404d"), "eval": ("#fbe8df", "#c0664a")},
    "pastel": {"data": ("#fbefcf", "#d9b45c"), "split": ("#fbe2de", "#d27d72"),
               "main": ("#ece6f7", "#9b86c9"), "sens": ("#e2edfb", "#7fa6db"),
               "cv": ("#ffffff", "#3d3d3a"), "eval": ("#e3f2e0", "#7cb173")},
}
STYLE = PALETTES[PALETTE]
if PALETTE != "pastel":   # serif font, like the other figures
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"]})

fig, ax = plt.subplots(figsize=(11.4, 13))
ax.set_xlim(0, 104)
ax.set_ylim(0, 128)
ax.axis("off")


def stage(y_top, y_bottom, label):
    ax.add_patch(FancyBboxPatch((1, y_bottom), 98, y_top - y_bottom,
                                boxstyle="round,pad=0,rounding_size=2.5", fill=False,
                                ec=MUTED, lw=1.2, ls=(0, (5, 4))))
    ax.text(4, y_top, f" {label} ", fontsize=14, fontweight="bold", color=INK, va="center",
            bbox=dict(fc="white", ec="none", pad=1))


def box(x, y_top, w, h, title, body, kind):
    fc, ec = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y_top - 1.3, title, ha="center", va="top", fontsize=11.8,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y_top - 4.4, body, ha="center", va="top", fontsize=10.6,
            color=INK_2, linespacing=1.35)


def arrow(x1, y1, x2, y2, dashed=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=12,
                                ls="--" if dashed else "-", shrinkA=0, shrinkB=0))


def line(xs, ys, dashed=False):
    ax.plot(xs, ys, color=INK, lw=1.2, ls=(0, (6, 4)) if dashed else "-", solid_capstyle="butt")


# Stage 1: Dataset
stage(126, 107, "Stage 1: Dataset")
box(3, 122.5, 29.5, 13, "Target (binary)",
    "Early mortality: death by 31 Dec\nof the year after diagnosis\n12 events in 145 patients (8.3%)", "data")
box(35.25, 122.5, 29.5, 13, "OLVG multiple myeloma cohort",
    "MDO reports, extracted in CTcue\n145 patients, 18 structured variables\n+ 4 Dutch free-text fields", "data")
box(67.5, 122.5, 29.5, 13, "Groups for error analysis",
    "Sex\nAge group (<65, 65-74, 75+)\n(not used as model input)", "data")
line([32.5, 35.25], [116, 116])
line([64.75, 67.5], [116, 116])
arrow(50, 109.5, 50, 99.5)

# Stage 2: Split and preprocessing
stage(103, 63, "Stage 2: Split and preprocessing")
box(29, 99.5, 42, 8, "Stratified 80/20 split",
    "stratified on outcome, fixed seed (42), made once", "split")
box(16, 87, 30, 8, "Development set", "n = 116 (10 events)", "split")
box(54, 87, 30, 8, "Held-out test set", "n = 29 (2 events)", "split")
arrow(42, 91.5, 31, 87)
arrow(58, 91.5, 69, 87)
box(10, 75, 80, 9.5, "Preprocessing (fitted on training folds only)",
    "Not-done codes \u2192 missing \u00b7 median imputation + standardisation (18 variables)\n"
    "TF-IDF vocabulary per fold \u00b7 frozen embeddings computed once, without labels", "split")
arrow(31, 79, 31, 75)

# Stage 3: Modelling
stage(59, 24, "Stage 3: Modelling")
line([50, 50], [65.5, 55.5])
line([28, 72], [55.5, 55.5])
arrow(28, 55.5, 28, 53)
arrow(72, 55.5, 72, 53)
box(6, 53, 44, 10.5, "Main analysis",
    "18 structured variables + one text representation:\nTF-IDF \u00b7 GloVe \u00b7 Word2Vec \u00b7 ClinicalBERT \u00b7 MedRoBERTa.nl\nBaseline: 18 structured variables only", "main")
box(54, 53, 40, 10.5, "Sensitivity analysis",
    "Same splits and folds, without uncertain labels:\nA: 6 deceased patients without a year\nB: A + 10 survivors with an open window", "sens")
arrow(28, 42.5, 28, 39.5)
arrow(72, 42.5, 72, 39.5)
box(10, 39.5, 80, 12.5, "Repeated stratified 5-fold cross-validation (10\u00d7, 50 splits)",
    "Logistic regression (L2, C = 0.1) \u00b7 Random forest (100 trees, max depth 3)\n"
    "Fixed hyperparameters, balanced class weights \u2192 10 text models + 2 baselines\n"
    "Per fold: balanced accuracy and FPR at 100% recall \u00b7 AUC-ROC", "cv")

# Stage 4: Evaluation
stage(20, 0.5, "Stage 4: Evaluation and error analysis")
line([50, 50], [27, 17.5])
line([18, 50], [17.5, 17.5])
arrow(18, 17.5, 18, 15.5)
arrow(50, 17.5, 50, 15.5)
box(3, 15.5, 30, 14, "Model comparison (SQ1, SQ2)",
    "Highest mean balanced accuracy\nat 100% recall + AUC-ROC\nCorrected resampled t-test\n(Nadeau\u2013Bengio) + Holm", "eval")
box(35, 15.5, 30, 14, "Test set",
    "Best model refitted on development set\nMinimum per-fold Youden threshold\nBalanced accuracy, sens., spec.\nPPV, NPV, AUC-ROC + 95% CI", "eval")
box(67, 15.5, 30, 14, "Error analysis (SQ3)",
    "Out-of-fold predicted probabilities\nfor all 145 patients\nBy sex and age group,\nrelative to the threshold", "eval")
arrow(65, 8.5, 67, 8.5)

# Dashed line: the held-out test set is used only once, for the final evaluation
line([84, 101.5], [83, 83], dashed=True)
line([101.5, 101.5], [83, 17.5], dashed=True)
line([57, 101.5], [17.5, 17.5], dashed=True)
arrow(57, 17.5, 57, 15.5, dashed=True)
ax.text(103, 50, "held-out test set (used once)", rotation=90, ha="center", va="center",
        fontsize=10.8, color=INK_2)

fig.tight_layout(pad=0.3)
fig.savefig(OUT, dpi=300, facecolor="white")
print(f"Saved: {OUT}")
