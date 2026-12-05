import numpy as np
import pandas as pd
from scipy import stats

# Table 5: the best model compared with each of the other nine models, with the
# corrected resampled t-test (Nadeau & Bengio, 2003) over the 50 splits and a Holm
# correction for the nine comparisons.
LOGREG_FILE = "auc_per_split_by_featureset.csv"       # from model_eval_lr.py
RF_FILE = "auc_per_split_by_featureset_rf.csv"        # from model_eval_rf.py
N_FOLDS = 5
TEST_TRAIN_RATIO = (1 / N_FOLDS) / (1 - 1 / N_FOLDS)   # n_validation / n_training = 0.25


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
        running_max = max(running_max, (m - rank) * p[idx])
        adj[idx] = min(1.0, running_max)
    return adj


allres = pd.concat([load(LOGREG_FILE, "LogReg"), load(RF_FILE, "RandomForest")], ignore_index=True)
allres["model_name"] = allres["model"] + " + " + allres["feature_set"]
wide = allres.pivot_table(index=["repeat_id", "fold_id"], columns="model_name", values="auc")
wide = wide.dropna()                                    # only splits where every model has an AUC
n_splits = len(wide)
print(f"Splits used (valid for all models): {n_splits}")

means = wide.mean().sort_values(ascending=False)
best = means.index[0]
print(f"Best model (highest mean AUC): {best}  (mean AUC {means.iloc[0]:.3f})\n")

rows = []
for other in means.index[1:]:
    # Corrected resampled t-test: the variance is increased because the training
    # sets of the splits overlap
    d = wide[best].values - wide[other].values
    var_d = d.var(ddof=1)
    if var_d == 0:
        p = 1.0
    else:
        t = d.mean() / np.sqrt((1 / n_splits + TEST_TRAIN_RATIO) * var_d)
        p = 2 * stats.t.sf(abs(t), df=n_splits - 1)
    rows.append({"best_model": best, "compared_with": other,
                 "mean_auc_best": means[best], "mean_auc_other": means[other],
                 "mean_diff": means[best] - means[other],
                 "p_corrected_50splits": p})

res = pd.DataFrame(rows)
res["p_corrected_50splits_holm"] = holm_adjust(res["p_corrected_50splits"].values)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
show = ["compared_with", "mean_auc_other", "mean_diff",
        "p_corrected_50splits", "p_corrected_50splits_holm"]
print("mean_diff = mean AUC of the best model minus mean AUC of the compared model\n")
print(res[show].round(4).to_string(index=False))
res.to_csv("stat_tests_results.csv", index=False)
print("\nSaved: stat_tests_results.csv")
