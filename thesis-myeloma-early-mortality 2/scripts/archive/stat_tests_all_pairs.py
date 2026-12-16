import itertools
import numpy as np
import pandas as pd
from scipy import stats

# Supplementary: all pairwise comparisons (not reported in the thesis).
# A) logistic regression vs random forest per text representation;
# B) all pairs of text representations within each classifier.
LOGREG_FILE = "auc_per_split_by_featureset.csv"       # from model_eval_lr.py
RF_FILE = "auc_per_split_by_featureset_rf.csv"        # from model_eval_rf.py

# For the Nadeau–Bengio correction: with 5 folds, n_validation / n_training = 0.25
N_FOLDS = 5
TEST_TRAIN_RATIO = (1 / N_FOLDS) / (1 - 1 / N_FOLDS)


def load(path, model_name):
    d = pd.read_csv(path)
    d["model"] = model_name
    return d[["model", "feature_set", "repeat_id", "fold_id", "auc"]]


def holm_adjust(pvals):
    """Holm step-down adjustment (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def paired_tests(a, b):
    """Paired comparison of two models on the same splits (difference a - b)."""
    d = a - b
    n = len(d)
    out = {"n_pairs": n, "mean_diff": d.mean(), "std_diff": d.std(ddof=1)}

    # Corrected resampled t-test (Nadeau & Bengio, 2003): the variance is increased
    # because the training sets of the splits overlap.
    var_d = d.var(ddof=1)
    if var_d == 0:
        out["p_corrected_t"] = 1.0
    else:
        t_stat = d.mean() / np.sqrt((1 / n + TEST_TRAIN_RATIO) * var_d)
        out["p_corrected_t"] = 2 * stats.t.sf(abs(t_stat), df=n - 1)
    return out


logreg = load(LOGREG_FILE, "LogReg")
rf = load(RF_FILE, "RandomForest")
allres = pd.concat([logreg, rf], ignore_index=True)

# One row per split, one column per model
allres["col"] = allres["model"] + "|" + allres["feature_set"]
wide = allres.pivot_table(index=["repeat_id", "fold_id"], columns="col", values="auc")
print(f"Splits in table: {len(wide)}\n")

rows = []

# A) Logistic regression vs random forest, per text representation
for fs in sorted(allres["feature_set"].unique()):
    ca, cb = f"LogReg|{fs}", f"RandomForest|{fs}"
    if ca not in wide or cb not in wide:
        continue
    pair = wide[[ca, cb]].dropna()
    res = paired_tests(pair[ca].values, pair[cb].values)
    rows.append({"comparison": "model", "A": ca, "B": cb, **res})

# B) All pairs of text representations, within each classifier
for model in ["LogReg", "RandomForest"]:
    cols = sorted(c for c in wide.columns if c.startswith(model + "|"))
    for ca, cb in itertools.combinations(cols, 2):
        pair = wide[[ca, cb]].dropna()
        res = paired_tests(pair[ca].values, pair[cb].values)
        rows.append({"comparison": f"featureset ({model})", "A": ca, "B": cb, **res})

results = pd.DataFrame(rows)

# Holm correction within each family of comparisons (the 5 classifier comparisons;
# the 10 pairs of text representations per classifier)
for p_col in ["p_corrected_t"]:
    results[p_col + "_holm"] = np.nan
    for fam, idx in results.groupby("comparison").groups.items():
        results.loc[idx, p_col + "_holm"] = holm_adjust(results.loc[idx, p_col].values)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
show = ["comparison", "A", "B", "n_pairs", "mean_diff", "p_corrected_t", "p_corrected_t_holm"]
print("mean_diff = mean AUC of A minus mean AUC of B (positive: A is better)\n")
print(results[show].round(4).to_string(index=False))

results.to_csv("stat_tests_all_pairs_results.csv", index=False)
print("\nSaved: stat_tests_all_pairs_results.csv")
print("\nReading guide: p_corrected_t is the Nadeau-Bengio corrected resampled paired t-test "
      "(accounts for overlapping CV training sets); p_corrected_t_holm also corrects for the "
      "number of comparisons within each family. Report the Holm-adjusted value.")
