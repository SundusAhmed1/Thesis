import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# Baseline: the same analysis as model_selection_threshold.py, but with only the
# 18 structured variables (no text). Same patients, same 50 splits, same settings.
# Each text model is compared with the baseline of the same classifier.
# Added after the test evaluation; it is not used to choose a model for the test set.
# Only aggregated results are saved.
DATA_FILE = "data_with_mortality_label.csv"
FOLDS_FILE = "repeated_cv_fold_assignments.csv"
TEXT_SPLITS_FILE = "recall100_cv_per_split.csv"    # from model_selection_threshold.py
TARGET_COL = "event_within_window"
DIAG_YEAR_COL = "diagy"
DEATH_YEAR_COL = "year deceased"
DECEASED_COL = "is_deceased"
NUMERIC_COLS = ["bsymp", "crab_c", "crab_r", "crab_a", "crab_b",
                "diagy", "mprotein", "vlkratio", "mprotein_comment",
                "whoscore", "plasmacelperc_bm", "plasmacelperc_per",
                "bsymp_fever", "bsymp_nightsweats", "bsymp_weightloss",
                "ctkahler", "ctkahler_blesions", "vlk_lam", "vlk_kappa",
                "iftper_report", "iftliq_report"]
N_FOLDS, SEED = 5, 42
TEST_TRAIN_RATIO = (1 / N_FOLDS) / (1 - 1 / N_FOLDS)   # n_validation / n_training = 0.25
BASELINE = "structured_only"

# Same three analyses as model_selection_threshold.py
ANALYSES = {"main": "no_exclusions", "A": None, "B": 2024}

df = pd.read_csv(DATA_FILE)
for c in NUMERIC_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# 1. Same variables as the main analysis (variables without any observed value excluded)
NUMERIC_COLS = [c for c in NUMERIC_COLS if not df[c].isna().all()]
print(f"Structured variables used: {len(NUMERIC_COLS)}")
y_all = df[TARGET_COL].astype(int).values

deceased = df[DECEASED_COL].astype(str).str.lower().eq("true")
diag = pd.to_numeric(df[DIAG_YEAR_COL], errors="coerce")
death = pd.to_numeric(df[DEATH_YEAR_COL], errors="coerce")
no_year = deceased & (diag.isna() | death.isna())
fold_all = pd.read_csv(FOLDS_FILE)


def make_model(name):
    if name == "LogReg":
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED)
    return RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=5,
                                  class_weight="balanced", random_state=SEED, n_jobs=-1)


def holm_adjust(pvals):
    """Holm step-down adjustment (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m, adj, running_max = len(p), np.empty(len(p)), 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adj[idx] = min(running_max, 1.0)
    return adj


def corrected_ttest(a, b):
    """Corrected resampled t-test (Nadeau & Bengio, 2003)."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    t = d.mean() / np.sqrt((1 / n + TEST_TRAIN_RATIO) * d.var(ddof=1))
    return 2 * stats.t.sf(abs(t), df=n - 1)


# 2. Cross-validation of the baseline, per analysis
rows = []
for label, first_year in ANALYSES.items():
    if first_year == "no_exclusions":
        excl = set()
    else:
        incomplete = ((diag.ge(first_year) & (y_all == 0)) if first_year
                      else pd.Series(False, index=df.index))
        excl = set(df.index[no_year | incomplete])
    fold_df = fold_all[~fold_all["row_index"].isin(excl)]

    for (rep, fold), g in fold_df.groupby(["repeat_id", "fold_id"]):
        tr = g.loc[g["split"] == "train", "row_index"].values
        va = g.loc[g["split"] == "val", "row_index"].values
        yv = y_all[va]
        if len(np.unique(yv)) < 2:
            continue
        # Imputation and scaling fitted on the training rows only
        imp, sc = SimpleImputer(strategy="median"), StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(df.loc[tr, NUMERIC_COLS]))
        X_va = sc.transform(imp.transform(df.loc[va, NUMERIC_COLS]))
        for model_name in ("LogReg", "RF"):
            p = make_model(model_name).fit(X_tr, y_all[tr]).predict_proba(X_va)[:, 1]
            # Threshold = lowest probability among the events, so that all events are detected
            thr = p[yv == 1].min()
            rows.append(dict(analysis=label, model=model_name, feature_set=BASELINE,
                             repeat_id=rep, fold_id=fold, auc=roc_auc_score(yv, p),
                             fpr_at_full_recall=np.mean(p[yv == 0] >= thr)))
    print(f"done: analysis {label}")

base = pd.DataFrame(rows)
base["balanced_accuracy"] = 1 - base["fpr_at_full_recall"] / 2   # sensitivity is 1
base.round(4).to_csv("baseline_cv_per_split.csv", index=False)

summ = (base.groupby(["analysis", "model"])
        .agg(mean_ba=("balanced_accuracy", "mean"), sd_ba=("balanced_accuracy", "std"),
             mean_fpr=("fpr_at_full_recall", "mean"),
             mean_auc=("auc", "mean"), sd_auc=("auc", "std"), n_splits=("auc", "count"))
        .reset_index())
summ.round(3).to_csv("baseline_cv_summary.csv", index=False)
print("\n--- Baseline (structured variables only), cross-validation ---")
print(summ.round(3).to_string(index=False))

# 3. Each text model against the baseline of the same classifier (main analysis, same splits)
text = pd.read_csv(TEXT_SPLITS_FILE)
text = text[text["analysis"] == "main"].copy()
text["balanced_accuracy"] = 1 - text["fpr_at_full_recall"] / 2
b_main = base[base["analysis"] == "main"]

tests = []
for (model_name, fs), g in text.groupby(["model", "feature_set"]):
    m = g.merge(b_main[b_main["model"] == model_name], on=["repeat_id", "fold_id"],
                suffixes=("_text", "_base"))
    tests.append(dict(model=model_name, feature_set=fs, n_splits=len(m),
                      ba_text=m["balanced_accuracy_text"].mean(),
                      ba_base=m["balanced_accuracy_base"].mean(),
                      diff_ba=(m["balanced_accuracy_text"] - m["balanced_accuracy_base"]).mean(),
                      p_ba=corrected_ttest(m["balanced_accuracy_text"], m["balanced_accuracy_base"]),
                      auc_text=m["auc_text"].mean(), auc_base=m["auc_base"].mean(),
                      diff_auc=(m["auc_text"] - m["auc_base"]).mean(),
                      p_auc=corrected_ttest(m["auc_text"], m["auc_base"])))
tests = pd.DataFrame(tests)
# Holm over the 10 comparisons, separately for balanced accuracy and AUC-ROC
tests["p_ba_holm"] = holm_adjust(tests["p_ba"].values)
tests["p_auc_holm"] = holm_adjust(tests["p_auc"].values)
tests = tests.sort_values(["model", "diff_ba"], ascending=[True, False])
tests.round(4).to_csv("baseline_vs_text_tests.csv", index=False)
print("\n--- Text models vs baseline of the same classifier (main analysis) ---")
print("diff = text model minus baseline; corrected resampled t-test, Holm over 10 comparisons")
print(tests[["model", "feature_set", "ba_text", "ba_base", "diff_ba", "p_ba", "p_ba_holm",
             "diff_auc", "p_auc_holm"]].round(3).to_string(index=False))
