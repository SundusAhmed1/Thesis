import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

DATA_FILE = "data_with_mortality_label.csv"
FOLDS_FILE = "repeated_cv_fold_assignments.csv"
TARGET_COL = "event_within_window"
TEXT_COL = "combined_text"
ID_COL = "pseudo_id"
SEX_COL = None                # None = detect automatically
AGE_COL = None                # None = detect automatically
AGE_BINS = [0, 65, 75, 200]   # age groups: <65, 65-74, 75+
AGE_LABELS = ["<65", "65-74", "75+"]
NUMERIC_COLS = ["bsymp", "crab_c", "crab_r", "crab_a", "crab_b",
                "diagy", "mprotein", "vlkratio", "mprotein_comment",
                "whoscore", "plasmacelperc_bm", "plasmacelperc_per",
                "bsymp_fever", "bsymp_nightsweats", "bsymp_weightloss",
                "ctkahler", "ctkahler_blesions", "vlk_lam", "vlk_kappa",
                "iftper_report", "iftliq_report"]
EMBEDDING_FILES = {"glove": "X_glove.npy", "word2vec": "X_w2v.npy",
                   "clinicalbert": "X_cbert.npy", "medroberta_nl": "X_medroberta_nl.npy"}

N_BOOT = 2000                 # bootstrap resamples for the test-set AUC interval

ACCENT = "#2a78d6"
INK, INK_2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"

df = pd.read_csv(DATA_FILE)
df[TEXT_COL] = df[TEXT_COL].fillna("")
for c in NUMERIC_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Exclude variables without any observed value
# (mprotein_comment, iftper_report and iftliq_report are empty for all patients)
EMPTY_COLS = [c for c in NUMERIC_COLS if df[c].isna().all()]
NUMERIC_COLS = [c for c in NUMERIC_COLS if c not in EMPTY_COLS]
print(f"Excluded, no observed value: {EMPTY_COLS}")
print(f"Structured variables used: {len(NUMERIC_COLS)}")
y_all = df[TARGET_COL].astype(int).values

EMB = {}
for name, path in EMBEDDING_FILES.items():
    try:
        arr = np.load(path)
        if arr.shape[0] == len(df):
            EMB[name] = arr
        else:
            print(f"Skipping {name}: {arr.shape[0]} rows, expected {len(df)}")
    except FileNotFoundError:
        print(f"Skipping {name}: {path} not found")
FEATURE_SETS = ["numeric_tfidf"] + list(EMB)

sex_col = SEX_COL if SEX_COL in df.columns else next(
    (c for c in df.columns if any(k in c.lower() for k in ["sex", "gender", "geslacht"])), None)
age_col = AGE_COL if AGE_COL in df.columns else next(
    (c for c in df.columns if c.lower().startswith("age") or "leeftijd" in c.lower()), None)
print(f"Sex column: {sex_col}  |  Age column: {age_col}")


def make_model(name):
    if name == "LogReg":
        return LogisticRegression(C=0.1, class_weight="balanced",   # L2 penalty is the default
                                  max_iter=1000, random_state=42)
    return RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=5,
                                  class_weight="balanced", random_state=42)


def build_features(fs, tr_idx, va_idx):
    """All preprocessing is fitted on the training rows only, to avoid data leakage."""
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    Xn_tr = sc.fit_transform(imp.fit_transform(df.loc[tr_idx, NUMERIC_COLS]))
    Xn_va = sc.transform(imp.transform(df.loc[va_idx, NUMERIC_COLS]))
    if fs == "numeric_tfidf":
        tf = TfidfVectorizer(max_features=500)
        Xt_tr = tf.fit_transform(df.loc[tr_idx, TEXT_COL]).toarray()
        Xt_va = tf.transform(df.loc[va_idx, TEXT_COL]).toarray()
    else:
        Xt_tr, Xt_va = EMB[fs][tr_idx], EMB[fs][va_idx]
    return np.hstack([Xn_tr, Xt_tr]), np.hstack([Xn_va, Xt_va])


def confusion(y, pred):
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    return tn, fp, fn, tp


def metrics(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion(y, pred)
    div = lambda a, b: a / b if b else np.nan
    auc = roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan
    return dict(n=len(y), events=int(y.sum()), TP=tp, FN=fn, FP=fp, TN=tn,
                sensitivity=div(tp, tp + fn), specificity=div(tn, tn + fp),
                PPV=div(tp, tp + fp), NPV=div(tn, tn + fn), AUC=auc)


# 1. Split
# The 80/20 split and the CV folds are made once, in 1_prep_data.py.
assert "set" in df.columns, "Re-run 1_prep_data.py: no 'set' column (80/20 split) found"
fold_df = pd.read_csv(FOLDS_FILE)
dev_idx = np.sort(df.index[df["set"] == "development"].values)
test_idx = np.sort(df.index[df["set"] == "test"].values)
assert not set(fold_df["row_index"]) & set(test_idx), "test patients found in the CV folds"
y_dev, y_test = y_all[dev_idx], y_all[test_idx]
print(f"\nDevelopment set: {len(dev_idx)} patients, {y_dev.sum()} events")
print(f"Test set:        {len(test_idx)} patients, {y_test.sum()} events")

# 2. Model comparison on the development set only (50 cross-validation splits)
splits = [(g.loc[g["split"] == "train", "row_index"].values, g.loc[g["split"] == "val", "row_index"].values)
          for _, g in fold_df.groupby(["repeat_id", "fold_id"])]
print(f"\nModel comparison: {len(FEATURE_SETS)} feature sets x 2 models x {len(splits)} splits "
      f"(development set only)...")

rows, oof = [], {}
for model_name in ["LogReg", "RandomForest"]:
    for fs in FEATURE_SETS:
        s = np.zeros(len(df)); cnt = np.zeros(len(df))
        for k, (tr_idx, va_idx) in enumerate(splits):
            if len(np.unique(y_all[va_idx])) < 2:
                rows.append(dict(model=model_name, feature_set=fs, split=k, auc=np.nan)); continue
            Xtr, Xva = build_features(fs, tr_idx, va_idx)
            m = make_model(model_name).fit(Xtr, y_all[tr_idx])
            p = m.predict_proba(Xva)[:, 1]
            s[va_idx] += p; cnt[va_idx] += 1
            rows.append(dict(model=model_name, feature_set=fs, split=k,
                             auc=roc_auc_score(y_all[va_idx], p)))
        oof[(model_name, fs)] = (s / np.maximum(cnt, 1))[dev_idx]   # averaged over repeats
        print(f"  done: {model_name} + {fs}")

cv = pd.DataFrame(rows)
cv.to_csv("cv_auc_development_set.csv", index=False)
summary = (cv.dropna(subset=["auc"]).groupby(["model", "feature_set"])["auc"]
           .agg(mean_auc="mean", std_auc="std", n_splits="count").reset_index()
           .sort_values("mean_auc", ascending=False))
summary.to_csv("cv_summary_development_set.csv", index=False)
print("\n=== Model comparison on the development set (cross-validated AUC) ===")
print(summary.round(3).to_string(index=False))

top = summary.iloc[0]
TOP_MODEL, TOP_FS = top["model"], top["feature_set"]
print(f"\nTop model (highest mean cross-validated AUC): {TOP_MODEL} + {TOP_FS}")

# 3. Threshold from the out-of-fold predictions of the development set
oof_prob = oof[(TOP_MODEL, TOP_FS)]
fpr, tpr, thr_grid = roc_curve(y_dev, oof_prob)
THRESHOLD = float(thr_grid[np.argmax(tpr - fpr)])          # Youden's J, development data only
print(f"Decision threshold (Youden's J on development out-of-fold predictions): {THRESHOLD:.3f}")

# 4. Evaluate the top model once on the test set
Xtr, Xte = build_features(TOP_FS, dev_idx, test_idx)
final = make_model(TOP_MODEL).fit(Xtr, y_dev)
test_prob = final.predict_proba(Xte)[:, 1]

res_dev = metrics(y_dev, oof_prob, THRESHOLD)
res_test = metrics(y_test, test_prob, THRESHOLD)

rng = np.random.default_rng(0)
boots = []
for _ in range(N_BOOT):
    b = rng.integers(0, len(y_test), len(y_test))
    if len(np.unique(y_test[b])) == 2:
        boots.append(roc_auc_score(y_test[b], test_prob[b]))
lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))

print("\n=== Top model: confusion matrices ===")
for label, r in [("Development (cross-validated, out-of-fold)", res_dev), ("TEST SET (held out)", res_test)]:
    print(f"\n{label}: n={r['n']}, events={r['events']}, AUC={r['AUC']:.3f}")
    print(f"             predicted no event | predicted event")
    print(f"  actual no event      {r['TN']:>5}        |   {r['FP']:>5}")
    print(f"  actual event         {r['FN']:>5}        |   {r['TP']:>5}")
    print(f"  sensitivity={r['sensitivity']:.2f}  specificity={r['specificity']:.2f}  "
          f"PPV={r['PPV']:.2f}  NPV={r['NPV']:.2f}")
print(f"\nTest-set AUC bootstrap 95% interval: {lo:.2f}-{hi:.2f} "
      f"({len(boots)} valid resamples; the test set has only {int(y_test.sum())} events, so treat this as very uncertain)")
pd.DataFrame([dict(set="development_oof", **res_dev), dict(set="test", **res_test)]
             ).to_csv("top_model_confusion_metrics.csv", index=False)

# 5. Misclassified patients
# predictions_and_errors.csv contains pseudonymised IDs: keep it inside the secure
# environment and never export or upload it.
detail = pd.DataFrame({
    "row_index": np.concatenate([dev_idx, test_idx]),
    "set": ["development_oof"] * len(dev_idx) + ["test"] * len(test_idx),
    "prob": np.concatenate([oof_prob, test_prob]),
    "actual": np.concatenate([y_dev, y_test]),
})
detail["predicted"] = (detail["prob"] >= THRESHOLD).astype(int)
detail["error"] = np.select([(detail.actual == 1) & (detail.predicted == 0),
                             (detail.actual == 0) & (detail.predicted == 1)],
                            ["false negative", "false positive"], "correct")
for c in [ID_COL, sex_col, age_col, "diagy", "year deceased"]:
    if c and c in df.columns:
        detail[c] = df.loc[detail["row_index"], c].values
if age_col:
    detail["age_group"] = pd.cut(pd.to_numeric(detail[age_col], errors="coerce"),
                                 bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(object).fillna("missing")
detail.to_csv("predictions_and_errors.csv", index=False)
print("\n=== False negatives (events the model missed) ===")
print(detail[detail.error == "false negative"].round(3).to_string(index=False))

# 6. Performance by sex and age group
subgroups = [(name, col) for name, col in [("sex", sex_col), ("age_group", "age_group" if age_col else None)] if col]
if subgroups:
    out = []
    for var, col in subgroups:
        for set_name in ["development_oof", "test"]:
            d = detail[detail["set"] == set_name]
            for g, dd in d.groupby(col, dropna=False):
                r = metrics(dd["actual"].values, dd["prob"].values, THRESHOLD)
                out.append(dict(variable=var, group=g, set=set_name, **r))
    sub = pd.DataFrame(out)
    sub.to_csv("subgroup_performance.csv", index=False)
    print("\n=== Performance by subgroup (same threshold; small groups = very uncertain) ===")
    print(sub.round(2).to_string(index=False))
else:
    print("\nNo sex or age column found: set SEX_COL / AGE_COL at the top of the script.")

# 7. Confusion matrices (figure)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), facecolor=SURFACE)
for ax, (title, r) in zip(axes, [("Development set\n(cross-validated predictions)", res_dev),
                                  ("Test set\n(held out)", res_test)]):
    M = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
    shade = M / np.maximum(M.sum(axis=1, keepdims=True), 1)     # colour = share of each actual class
    ax.imshow(shade, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#fcfcfb", ACCENT]),
              vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=18,
                    color="white" if shade[i, j] > 0.6 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No event", "Event"], color=INK_2)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No event", "Event"], color=INK_2)
    ax.set_xlabel("Predicted", color=INK_2); ax.set_ylabel("Actual", color=INK_2)
    ax.set_title(f"{title}\nsens {r['sensitivity']:.2f} | spec {r['specificity']:.2f} | AUC {r['AUC']:.2f}",
                 fontsize=10, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color("#c3c2b7")
fig.suptitle(f"Confusion matrices: {TOP_MODEL} + {TOP_FS} (threshold {THRESHOLD:.2f})",
             x=0.02, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("confusion_matrices_top_model.png", dpi=150, facecolor=SURFACE)
plt.show()

print("\nSaved: cv_auc_development_set.csv, cv_summary_development_set.csv, "
      "top_model_confusion_metrics.csv, predictions_and_errors.csv, subgroup_performance.csv, "
      "confusion_matrices_top_model.png")
