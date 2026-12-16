import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

# Sensitivity analyses A and B (Table 9 and Table C1):
#   A: without the deceased patients whose year of diagnosis or death is missing
#   B: as A, and also without the surviving patients diagnosed in 2024 or later,
#      whose outcome window had not ended at data export (15 July 2025)
# The same 80/20 split and 50 CV folds are used, with the excluded patients dropped,
# so differences with the main analysis come only from removing these patients.
# Only aggregated results are saved.
DATA_FILE = "data_with_mortality_label.csv"
FOLDS_FILE = "repeated_cv_fold_assignments.csv"
MAIN_LR_FILE = "auc_per_split_by_featureset.csv"      # from model_eval_lr.py
MAIN_RF_FILE = "auc_per_split_by_featureset_rf.csv"   # from model_eval_rf.py
TARGET_COL = "event_within_window"
TEXT_COL = "combined_text"
DIAG_YEAR_COL = "diagy"
DEATH_YEAR_COL = "year deceased"
DECEASED_COL = "is_deceased"
NUMERIC_COLS = ["bsymp", "crab_c", "crab_r", "crab_a", "crab_b",
                "diagy", "mprotein", "vlkratio", "mprotein_comment",
                "whoscore", "plasmacelperc_bm", "plasmacelperc_per",
                "bsymp_fever", "bsymp_nightsweats", "bsymp_weightloss",
                "ctkahler", "ctkahler_blesions", "vlk_lam", "vlk_kappa",
                "iftper_report", "iftliq_report"]
EMBEDDING_FILES = {"glove": "X_glove.npy", "word2vec": "X_w2v.npy",
                   "clinicalbert": "X_cbert.npy", "medroberta_nl": "X_medroberta_nl.npy"}
TOP_MODEL = ("LogReg", "clinicalbert")   # best model of the MAIN analysis (kept fixed)
N_BOOT = 2000

# The two analyses: name -> (first incomplete year, output CV file, output test file)
ANALYSES = {"A": (None, "sensitivity_cv_summary.csv", "sensitivity_test_metrics.csv"),
            "B": (2024, "sensitivity2_cv_summary.csv", "sensitivity2_test_metrics.csv")}

# Test-set result of the MAIN analysis (Section 4.4), for Table 9
MAIN_TEST = {"AUC": 0.593, "AUC_CI_low": 0.12, "AUC_CI_high": 1.00, "threshold": 0.188,
             "TP": 1, "FN": 1, "FP": 14, "TN": 13}
NAMES = {"clinicalbert": "ClinicalBERT", "glove": "GloVe", "word2vec": "Word2Vec",
         "medroberta_nl": "MedRoBERTa.nl", "numeric_tfidf": "TF-IDF"}
CLF = {"LogReg": "LR", "RF": "RF"}

df = pd.read_csv(DATA_FILE)
df[TEXT_COL] = df[TEXT_COL].fillna("")
for c in NUMERIC_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Exclude variables without any observed value
EMPTY_COLS = [c for c in NUMERIC_COLS if df[c].isna().all()]
NUMERIC_COLS = [c for c in NUMERIC_COLS if c not in EMPTY_COLS]
print(f"Excluded, no observed value: {EMPTY_COLS}")
print(f"Structured variables used: {len(NUMERIC_COLS)}")
y_all = df[TARGET_COL].astype(int).values

deceased = df[DECEASED_COL].astype(str).str.lower().eq("true")
diag = pd.to_numeric(df[DIAG_YEAR_COL], errors="coerce")
death = pd.to_numeric(df[DEATH_YEAR_COL], errors="coerce")
no_year = deceased & (diag.isna() | death.isna())

fold_all = pd.read_csv(FOLDS_FILE)
EMB = {}
for name, path in EMBEDDING_FILES.items():
    if os.path.exists(path):
        arr = np.load(path)
        if arr.shape[0] == len(df):
            EMB[name] = arr
FEATURE_SETS = ["numeric_tfidf"] + list(EMB)


def make_model(name):
    if name == "LogReg":
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
    return RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=5,
                                  class_weight="balanced", random_state=42, n_jobs=-1)


def build_features(fs, tr_idx, va_idx):
    """Same preprocessing as the main analysis, fitted on the training rows only."""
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


# Main-analysis CV means per model (for the comparison)
main_rows = []
for path, model_name in ((MAIN_LR_FILE, "LogReg"), (MAIN_RF_FILE, "RF")):
    if os.path.exists(path):
        m = pd.read_csv(path).dropna(subset=["auc"]).groupby("feature_set")["auc"].mean()
        main_rows += [{"model": model_name, "feature_set": k, "mean_auc_main": v} for k, v in m.items()]
main_cv = pd.DataFrame(main_rows)

summary = {}   # per analysis: sizes, CV table, test row
for label, (first_year, out_cv, out_test) in ANALYSES.items():
    print("\n" + "=" * 70 + f"\nSENSITIVITY ANALYSIS {label}\n" + "=" * 70)

    # 1. Patients to exclude (only non-events can have an uncertain label)
    incomplete = ((diag.ge(first_year) & (y_all == 0)) if first_year
                  else pd.Series(False, index=df.index))
    uncertain = no_year | incomplete
    excl = set(df.index[uncertain])
    print(f"Deceased, year of diagnosis or death missing: {int(no_year.sum())}")
    print(f"Non-events with an open outcome window (diagnosed >= {first_year}): {int(incomplete.sum())}")
    print(f"Total excluded: {len(excl)}  (events among them: {int(y_all[list(excl)].sum())})")

    # 2. Same split and folds, without the excluded patients
    fold_df = fold_all[~fold_all["row_index"].isin(excl)]
    dev_idx = np.sort(np.array([i for i in df.index[df["set"] == "development"] if i not in excl]))
    test_idx = np.sort(np.array([i for i in df.index[df["set"] == "test"] if i not in excl]))
    print(f"Development set: {len(dev_idx)} patients, {y_all[dev_idx].sum()} events")
    print(f"Test set:        {len(test_idx)} patients, {y_all[test_idx].sum()} events")

    # 3. Cross-validation on the development set (same 50 splits)
    splits = [(g.loc[g["split"] == "train", "row_index"].values,
               g.loc[g["split"] == "val", "row_index"].values)
              for _, g in fold_df.groupby(["repeat_id", "fold_id"])]
    rows, oof = [], {}
    for model_name in ("LogReg", "RF"):
        for fs in FEATURE_SETS:
            aucs, probs = [], {i: [] for i in dev_idx}
            for tr, va in splits:
                if len(np.unique(y_all[va])) < 2:
                    continue
                X_tr, X_va = build_features(fs, tr, va)
                m = make_model(model_name).fit(X_tr, y_all[tr])
                p = m.predict_proba(X_va)[:, 1]
                aucs.append(roc_auc_score(y_all[va], p))
                for i, pi in zip(va, p):
                    probs[i].append(pi)
            rows.append({"model": model_name, "feature_set": fs,
                         "mean_auc_sensitivity": np.mean(aucs),
                         "sd_auc_sensitivity": np.std(aucs, ddof=1), "n_valid_splits": len(aucs)})
            oof[(model_name, fs)] = np.array([np.mean(probs[i]) for i in dev_idx])
            print(f"  {model_name:6s} {fs:14s} mean AUC = {np.mean(aucs):.3f}")
    cv = pd.DataFrame(rows)
    if len(main_cv):
        cv = cv.merge(main_cv, on=["model", "feature_set"], how="left")
        cv["difference"] = cv["mean_auc_sensitivity"] - cv["mean_auc_main"]
    cv = cv.sort_values("mean_auc_sensitivity", ascending=False)
    cv.round(3).to_csv(out_cv, index=False)
    print(f"\n--- Cross-validated AUC, analysis {label} vs main analysis ---")
    print(cv.round(3).to_string(index=False))
    print(f"Best model in analysis {label}: {cv.iloc[0]['model']} + {cv.iloc[0]['feature_set']}")

    # 4. Test set: the top model of the main analysis, same procedure
    model_name, fs = TOP_MODEL
    fpr, tpr, thr = roc_curve(y_all[dev_idx], oof[TOP_MODEL])
    thr = thr[np.isfinite(thr)]
    fpr, tpr = fpr[-len(thr):], tpr[-len(thr):]
    threshold = float(thr[np.argmax(tpr - fpr)])     # Youden's J on development data only

    X_dev, X_test = build_features(fs, dev_idx, test_idx)
    p_test = make_model(model_name).fit(X_dev, y_all[dev_idx]).predict_proba(X_test)[:, 1]
    y_test = y_all[test_idx]
    pred = (p_test >= threshold).astype(int)
    tp = int(((y_test == 1) & (pred == 1)).sum()); fn = int(((y_test == 1) & (pred == 0)).sum())
    fp = int(((y_test == 0) & (pred == 1)).sum()); tn = int(((y_test == 0) & (pred == 0)).sum())
    auc_test = roc_auc_score(y_test, p_test) if len(np.unique(y_test)) == 2 else np.nan

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(y_test), len(y_test))
        if len(np.unique(y_test[b])) == 2:
            boot.append(roc_auc_score(y_test[b], p_test[b]))
    lo, hi = (np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan))

    div = lambda a, b: a / b if b else np.nan
    test_row = {"model": f"{model_name} + {fs}", "threshold": threshold, "n": len(y_test),
                "events": int(y_test.sum()), "AUC": auc_test, "AUC_CI_low": lo, "AUC_CI_high": hi,
                "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
                "PPV": div(tp, tp + fp), "NPV": div(tn, tn + fn)}
    pd.DataFrame([test_row]).round(3).to_csv(out_test, index=False)
    print(f"\n--- Test set, {model_name} + {fs} (threshold {threshold:.3f}) ---")
    print(f"AUC {auc_test:.3f} (bootstrap 95% CI {lo:.2f}-{hi:.2f}, {len(boot)} valid resamples)")
    print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}")

    summary[label] = {"excluded": len(excl), "n_dev": len(dev_idx), "e_dev": int(y_all[dev_idx].sum()),
                      "n_test": len(test_idx), "e_test": int(y_test.sum()), "cv": cv, "test": test_row}

# Tables
print("\n" + "=" * 70 + "\nTABLES\n" + "=" * 70)

# Table 9: top model, main vs A vs B
top_main = main_cv[(main_cv.model == TOP_MODEL[0]) & (main_cv.feature_set == TOP_MODEL[1])]
rows = [{"Analysis": "Main analysis", "Excluded": 0,
         "Development, n (events)": f"{int((df['set'] == 'development').sum())} "
                                    f"({int(y_all[df['set'] == 'development'].sum())})",
         "Test, n (events)": f"{int((df['set'] == 'test').sum())} ({int(y_all[df['set'] == 'test'].sum())})",
         "CV AUC-ROC": f"{top_main['mean_auc_main'].iloc[0]:.3f}" if len(top_main) else "",
         "Test AUC-ROC (95% CI)": f"{MAIN_TEST['AUC']:.3f} ({MAIN_TEST['AUC_CI_low']:.2f}–"
                                  f"{MAIN_TEST['AUC_CI_high']:.2f})",
         "Threshold": f"{MAIN_TEST['threshold']:.3f}",
         "TP/FN/FP/TN": f"{MAIN_TEST['TP']}/{MAIN_TEST['FN']}/{MAIN_TEST['FP']}/{MAIN_TEST['TN']}"}]
for label, s in summary.items():
    cv, t = s["cv"], s["test"]
    top = cv[(cv.model == TOP_MODEL[0]) & (cv.feature_set == TOP_MODEL[1])]["mean_auc_sensitivity"].iloc[0]
    rows.append({"Analysis": label, "Excluded": s["excluded"],
                 "Development, n (events)": f"{s['n_dev']} ({s['e_dev']})",
                 "Test, n (events)": f"{s['n_test']} ({s['e_test']})",
                 "CV AUC-ROC": f"{top:.3f}",
                 "Test AUC-ROC (95% CI)": f"{t['AUC']:.3f} ({t['AUC_CI_low']:.2f}–{t['AUC_CI_high']:.2f})",
                 "Threshold": f"{t['threshold']:.3f}",
                 "TP/FN/FP/TN": f"{t['TP']}/{t['FN']}/{t['FP']}/{t['TN']}"})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("table_sensitivity_top_model.csv", index=False)

# Table C1 (appendix): all ten models, CV AUC-ROC in the main analysis, A and B
app = main_cv.copy()
for label, s in summary.items():
    app = app.merge(s["cv"][["model", "feature_set", "mean_auc_sensitivity"]].rename(
        columns={"mean_auc_sensitivity": label}), on=["model", "feature_set"], how="outer")
    app[f"Diff {label}"] = app[label] - app["mean_auc_main"]
app["Classifier"] = app["model"].map(CLF)
app["Text representation"] = app["feature_set"].map(NAMES).fillna(app["feature_set"])
app = app.rename(columns={"mean_auc_main": "Main"}).sort_values("Main", ascending=False)
app = app[["Classifier", "Text representation", "Main", "A", "Diff A", "B", "Diff B"]].round(3)
print("\n" + app.to_string(index=False))
for label in ANALYSES:
    print(f"Analysis {label}: change vs main analysis {app[f'Diff {label}'].min():+.3f} "
          f"to {app[f'Diff {label}'].max():+.3f}")
app.to_csv("table_sensitivity_all_models.csv", index=False)

# Table 9 as an image, in the same style as the other tables
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes",
                                    "Times", "DejaVu Serif"], "font.size": 9.5})
cols = list(table.columns)
heads = ["Analysis", "Excluded", "Development,\nn (events)", "Test,\nn (events)", "CV AUC-ROC",
         "Test AUC-ROC\n(95% CI)", "Threshold", "TP/FN/FP/TN"]
xs = [0.12, 1.45, 2.35, 3.65, 4.75, 5.85, 7.45, 8.35]
W, rh = 9.6, 0.34
H = rh * (len(table) + 1.6) + 1.3
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, H)
y0 = H - 0.3
ax.text(0.12, y0, "Table 9.", fontweight="bold", va="center")
ax.text(0.75, y0, "Sensitivity analyses for the top model (logistic regression + ClinicalBERT).",
        style="italic", va="center")
y0 -= 0.3
ax.plot([0.12, W - 0.12], [y0, y0], color="black", lw=1.2)
y0 -= rh * 0.8
for x, h in zip(xs, heads):
    ax.text(x, y0, h, va="center", linespacing=1.1)
y0 -= rh * 0.8
ax.plot([0.12, W - 0.12], [y0, y0], color="black", lw=0.6)
for _, r in table.iterrows():
    y0 -= rh / 2
    for x, c in zip(xs, cols):
        ax.text(x, y0, str(r[c]), va="center")
    y0 -= rh / 2
ax.plot([0.12, W - 0.12], [y0, y0], color="black", lw=1.2)
ax.text(0.12, y0 - 0.12, "Note. A = without the 6 deceased patients without a recorded year of diagnosis "
        "or death; B = A and without the 10 surviving patients\ndiagnosed in 2024 or later. Same split and "
        "folds in all analyses; CV = mean over the 50 splits; threshold chosen with Youden's J on the "
        "development set.", va="top", fontsize=8.5, linespacing=1.4)
fig.savefig("table_sensitivity_top_model.png", dpi=300, facecolor="white", bbox_inches="tight")

print("\nSaved in", os.getcwd())
for f in ("sensitivity_cv_summary.csv", "sensitivity_test_metrics.csv", "sensitivity2_cv_summary.csv",
          "sensitivity2_test_metrics.csv", "table_sensitivity_top_model.csv",
          "table_sensitivity_top_model.png", "table_sensitivity_all_models.csv"):
    print("  ", f, "OK" if os.path.exists(f) else "MISSING")
