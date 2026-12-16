import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold

# Model selection at 100% recall: missing an early death is worse than a false alarm,
# so the best model is the one with the fewest false alarms when all events are detected.
# Run for the main analysis and for sensitivity analyses A and B, with the same split and folds.
# Only aggregated results are saved, plus one figure with one point per patient (no IDs).
DATA_FILE = "data_with_mortality_label.csv"
FOLDS_FILE = "repeated_cv_fold_assignments.csv"
TARGET_COL = "event_within_window"
TEXT_COL = "combined_text"
SEX_COL = "gender"
AGE_COL = "age"
AGE_BINS = [0, 65, 75, 200]   # age groups: <65, 65-74, 75+
AGE_LABELS = ["<65", "65–74", "75+"]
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
N_FOLDS, N_REPEATS, SEED = 5, 10, 42
N_BOOT = 2000
TEST_TRAIN_RATIO = (1 / N_FOLDS) / (1 - 1 / N_FOLDS)   # n_validation / n_training = 0.25

# main = no exclusions; A = without deceased patients without a year;
# B = A and without survivors diagnosed in 2024 or later (open outcome window)
ANALYSES = {"main": "no_exclusions", "A": None, "B": 2024}

# "oof" = out-of-fold predictions; "in_sample" = refit on all patients (optimistic)
PROB_MODE = "oof"
MAIN_RULE = "youden_min"   # minimum over the folds of the per-fold Youden threshold


# Table numbers in the thesis (change here if the numbering changes)
TABLE_NO = {"cv": "4", "stats": "5", "test": "6", "groups": "7", "sens": "8",
            "sens_all": "C1", "rules": "C2"}
NAMES = {"clinicalbert": "ClinicalBERT", "glove": "GloVe", "word2vec": "Word2Vec",
         "medroberta_nl": "MedRoBERTa.nl", "numeric_tfidf": "TF-IDF"}
CLF = {"LogReg": "LR", "RF": "RF"}
RULE_NAMES = {"recall100_min": "Minimum over folds, 100% recall",
              "youden_min": "Minimum over folds, Youden",
              "recall100_med": "Median over folds, 100% recall",
              "recall100_oof": "100% recall, pooled out-of-fold",
              "youden_oof": "Youden, pooled out-of-fold"}

# Same grey scheme as the other figures and tables
DARK, LIGHT = "#404040", "#bdbdbd"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes",
                                    "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 12, "axes.edgecolor": "black", "axes.linewidth": 0.8})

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
MODELS = [(m, fs) for m in ("LogReg", "RF") for fs in FEATURE_SETS]


def make_model(name):
    if name == "LogReg":
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED)
    return RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=5,
                                  class_weight="balanced", random_state=SEED, n_jobs=-1)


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


def youden_threshold(y, p):
    """Threshold with the highest sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y, p)
    keep = np.isfinite(thr)
    return float(thr[keep][np.argmax((tpr - fpr)[keep])])


def confusion(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
    div = lambda a, b: a / b if b else np.nan
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, sensitivity=div(tp, tp + fn),
                specificity=div(tn, tn + fp), FPR=div(fp, fp + tn),
                PPV=div(tp, tp + fp), NPV=div(tn, tn + fn), flagged_pct=100 * pred.mean())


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
    """Corrected resampled t-test (Nadeau & Bengio, 2003): the variance is increased
    because the training sets of the splits overlap."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    t = d.mean() / np.sqrt((1 / n + TEST_TRAIN_RATIO) * d.var(ddof=1))
    return 2 * stats.t.sf(abs(t), df=n - 1)


def draw_table(t, number, title, note, out_png):
    """Table as an image, in the same style as the other tables of the thesis."""
    cols = list(t.columns)
    cw = 0.085                                    # inch per character at font size 9.5
    widths = [max(max(len(l) for l in str(c).split("\n")),
                  max(len(l) for v in t[c] for l in str(v).split("\n"))) * cw + 0.3 for c in cols]
    xs = np.concatenate([[0.12], 0.12 + np.cumsum(widths)[:-1]])
    W = max(0.24 + sum(widths), 6.0)
    rh = 0.32
    n_head = max(len(str(c).split("\n")) for c in cols)
    H = rh * (len(t) + 0.6 * n_head + 1) + 1.3
    with plt.rc_context({"font.size": 9.5}):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, H)
        y = H - 0.3
        ax.text(0.12, y, f"Table {number}.", fontweight="bold", va="center")
        ax.text(0.12 + 0.11 * (len(number) + 6), y, title, style="italic", va="center")
        y -= 0.3
        ax.plot([0.12, W - 0.12], [y, y], color="black", lw=1.2)
        y -= rh * 0.4 * n_head + 0.05
        for x, c in zip(xs, cols):
            ax.text(x, y, c, va="center", linespacing=1.1)
        y -= rh * 0.4 * n_head + 0.05
        ax.plot([0.12, W - 0.12], [y, y], color="black", lw=0.6)
        for _, r in t.iterrows():
            y -= rh / 2
            for x, c in zip(xs, cols):
                ax.text(x, y, str(r[c]), va="center")
            y -= rh / 2
        ax.plot([0.12, W - 0.12], [y, y], color="black", lw=1.2)
        if note:
            ax.text(0.12, y - 0.12, note, va="top", fontsize=8.5, linespacing=1.4)
        fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)


f3 = lambda x: f"{x:.3f}"
f2 = lambda x: "\u2013" if pd.isna(x) else f"{x:.2f}"
fp = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"


best_main = None
split_rows, summary_rows, test_rows, ttest_rows, sizes = [], [], [], [], {}

for label, first_year in ANALYSES.items():
    print("\n" + "=" * 70 + f"\nANALYSIS: {label}\n" + "=" * 70)

    # 1. Patients to exclude (only non-events can have an uncertain label)
    if first_year == "no_exclusions":
        excl = set()
    else:
        incomplete = ((diag.ge(first_year) & (y_all == 0)) if first_year
                      else pd.Series(False, index=df.index))
        excl = set(df.index[no_year | incomplete])
    fold_df = fold_all[~fold_all["row_index"].isin(excl)]
    dev_idx = np.sort(np.array([i for i in df.index[df["set"] == "development"] if i not in excl]))
    test_idx = np.sort(np.array([i for i in df.index[df["set"] == "test"] if i not in excl]))
    y_dev, y_test = y_all[dev_idx], y_all[test_idx]
    sizes[label] = dict(excluded=len(excl), n_dev=len(dev_idx), e_dev=int(y_dev.sum()),
                        n_test=len(test_idx), e_test=int(y_test.sum()))
    print(f"Excluded: {len(excl)} | development {len(dev_idx)} ({y_dev.sum()} events) | "
          f"test {len(test_idx)} ({y_test.sum()} events)")

    # 2. Cross-validation on the development set (same 50 splits)
    splits = [(k, g.loc[g["split"] == "train", "row_index"].values,
               g.loc[g["split"] == "val", "row_index"].values)
              for k, g in fold_df.groupby(["repeat_id", "fold_id"])]
    oof = {}
    for model_name, fs in MODELS:
        s, cnt = np.zeros(len(df)), np.zeros(len(df))
        for (rep, fold), tr, va in splits:
            yv = y_all[va]
            if len(np.unique(yv)) < 2:
                continue
            X_tr, X_va = build_features(fs, tr, va)
            p = make_model(model_name).fit(X_tr, y_all[tr]).predict_proba(X_va)[:, 1]
            s[va] += p; cnt[va] += 1
            # Threshold = lowest probability among the events, so that all events are detected
            thr_r100 = p[yv == 1].min()
            split_rows.append(dict(analysis=label, model=model_name, feature_set=fs,
                                   repeat_id=rep, fold_id=fold, auc=roc_auc_score(yv, p),
                                   fpr_at_full_recall=np.mean(p[yv == 0] >= thr_r100),
                                   thr_recall100=thr_r100, thr_youden=youden_threshold(yv, p)))
        oof[(model_name, fs)] = (s / np.maximum(cnt, 1))[dev_idx]
        print(f"  done: {model_name} + {fs}")

    sp = pd.DataFrame([r for r in split_rows if r["analysis"] == label])
    summ = (sp.groupby(["model", "feature_set"])
            .agg(mean_fpr=("fpr_at_full_recall", "mean"), sd_fpr=("fpr_at_full_recall", "std"),
                 mean_auc=("auc", "mean"), sd_auc=("auc", "std"), n_splits=("auc", "count"))
            .reset_index().sort_values("mean_fpr"))
    summ.insert(0, "analysis", label)
    summary_rows.append(summ)
    print(f"\n--- Cross-validation, analysis {label} (sorted by mean FPR at 100% recall) ---")
    print(summ.round(3).to_string(index=False))

    best_fpr = tuple(summ.iloc[0][["model", "feature_set"]])
    best_auc = tuple(summ.sort_values("mean_auc", ascending=False).iloc[0][["model", "feature_set"]])
    print(f"Best model on FPR: {best_fpr[0]} + {best_fpr[1]}")
    print(f"Best model on AUC: {best_auc[0]} + {best_auc[1]}"
          + ("  (same model)" if best_fpr == best_auc else "  (DIFFERENT model)"))

    # 3. Best model against the other nine on the FPR (main analysis only)
    if label == "main":
        best_main = best_fpr
        wide = sp.assign(key=sp["model"] + "|" + sp["feature_set"]).pivot_table(
            index=["repeat_id", "fold_id"], columns="key", values="fpr_at_full_recall")
        bkey = f"{best_fpr[0]}|{best_fpr[1]}"
        for other in wide.columns.drop(bkey):
            ttest_rows.append(dict(best_model=bkey, compared_with=other,
                                   mean_fpr_best=wide[bkey].mean(), mean_fpr_other=wide[other].mean(),
                                   mean_diff=wide[other].mean() - wide[bkey].mean(),
                                   p_corrected=corrected_ttest(wide[other], wide[bkey])))
        tt = pd.DataFrame(ttest_rows)
        tt["p_corrected_holm"] = holm_adjust(tt["p_corrected"].values)
        tt = tt.sort_values("p_corrected")
        tt.round(4).to_csv("recall100_stat_tests.csv", index=False)
        print("\n--- Corrected resampled t-test on the FPR, Holm-adjusted ---")
        print(tt.round(3).to_string(index=False))

    # 4. Threshold for the test set, for the best model of the main analysis.
    # Main rule: the lowest per-fold Youden threshold; the other rules are reported for comparison.
    model_name, fs = best_main
    bsp = sp[(sp["model"] == model_name) & (sp["feature_set"] == fs)]
    p_oof, y_oof = oof[best_main], y_dev
    thresholds = {"recall100_min": bsp["thr_recall100"].min(),
                  "youden_min": bsp["thr_youden"].min(),
                  "recall100_med": bsp["thr_recall100"].median(),
                  "recall100_oof": p_oof[y_oof == 1].min(),
                  "youden_oof": youden_threshold(y_oof, p_oof)}
    print(f"\nBest model (main): {model_name} + {fs}")
    print("Thresholds: " + ", ".join(f"{k} {v:.3f}" for k, v in thresholds.items()))

    # 5. Refit on the development set and evaluate once on the test set
    X_dev, X_test = build_features(fs, dev_idx, test_idx)
    p_test = make_model(model_name).fit(X_dev, y_dev).predict_proba(X_test)[:, 1]
    auc_test = roc_auc_score(y_test, p_test) if len(np.unique(y_test)) == 2 else np.nan
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(y_test), len(y_test))
        if len(np.unique(y_test[b])) == 2:
            boot.append(roc_auc_score(y_test[b], p_test[b]))
    lo, hi = (np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan))
    print(f"Test AUC {auc_test:.3f} (bootstrap 95% CI {lo:.2f}-{hi:.2f}, {len(boot)} valid resamples)")

    for rule, thr in thresholds.items():
        for set_name, y, p in (("development_oof", y_dev, oof[best_main]), ("test", y_test, p_test)):
            r = confusion(y, p, thr)
            test_rows.append(dict(analysis=label, model=f"{model_name} + {fs}", threshold_rule=rule,
                                  threshold=thr, set=set_name, n=len(y), events=int(y.sum()),
                                  AUC=roc_auc_score(y, p),
                                  AUC_CI_low=lo if set_name == "test" else np.nan,
                                  AUC_CI_high=hi if set_name == "test" else np.nan, **r))
            print(f"  {rule:13s} {set_name:16s} threshold {thr:.3f}: TP {r['TP']} FN {r['FN']} "
                  f"FP {r['FP']} TN {r['TN']} | sens {r['sensitivity']:.2f} spec {r['specificity']:.2f} "
                  f"PPV {r['PPV']:.2f} | flagged {r['flagged_pct']:.0f}%")

    if label == "main":
        main_thresholds = thresholds

pd.DataFrame(split_rows).round(4).to_csv("recall100_cv_per_split.csv", index=False)
summary = pd.concat(summary_rows)
summary.round(3).to_csv("recall100_cv_summary.csv", index=False)
res = pd.DataFrame(test_rows)
res.round(3).to_csv("recall100_test_results.csv", index=False)

# Confusion matrices at the main threshold, in the format of results_figures.py (Figure 6)
cm = res[(res["analysis"] == "main") & (res["threshold_rule"] == MAIN_RULE)]
cm[["set", "n", "events", "TP", "FN", "FP", "TN", "sensitivity", "specificity", "PPV", "NPV",
    "AUC"]].round(3).to_csv("recall100_confusion_metrics.csv", index=False)

# 6. Predicted probabilities of the best model for all patients, by sex and age group
# Out-of-fold, so that every patient is predicted by a model that has not seen them
model_name, fs = best_main
all_idx = np.arange(len(df))
if PROB_MODE == "oof":
    s, cnt = np.zeros(len(df)), np.zeros(len(df))
    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    for tr, va in rskf.split(all_idx, y_all):
        X_tr, X_va = build_features(fs, tr, va)
        s[va] += make_model(model_name).fit(X_tr, y_all[tr]).predict_proba(X_va)[:, 1]
        cnt[va] += 1
    prob_all = s / cnt
else:
    X_tr, _ = build_features(fs, all_idx, all_idx)
    prob_all = make_model(model_name).fit(X_tr, y_all).predict_proba(X_tr)[:, 1]

sex = df[SEX_COL].astype(str).str.strip().str.lower()
sex = np.where(sex.str.startswith("m"), "Men",
               np.where(sex.str.startswith(("v", "f", "w")), "Women", "Unknown"))
age_group = pd.cut(pd.to_numeric(df[AGE_COL], errors="coerce"), bins=AGE_BINS, labels=AGE_LABELS,
                   right=False).astype(object).fillna("Unknown").values
thr = main_thresholds[MAIN_RULE]

rng = np.random.default_rng(1)   # vertical jitter, so that overlapping points stay visible
panels = [("(a) Sex", sex, {"Men": ("o", "white"), "Women": ("^", DARK)}),
          ("(b) Age group", age_group, {AGE_LABELS[0]: ("o", "white"), AGE_LABELS[1]: ("s", LIGHT),
                                        AGE_LABELS[2]: ("^", DARK)})]
fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2), sharex=True)
for ax, (title, groups, style) in zip(axes, panels):
    for row, y in enumerate([0, 1]):
        for g, (marker, fc) in style.items():
            m = (y_all == y) & (groups == g)
            ax.scatter(prob_all[m], row + rng.uniform(-0.18, 0.18, m.sum()), s=34, marker=marker,
                       facecolors=fc, edgecolors="black", linewidths=0.8,
                       label=g if row == 0 else None, zorder=3)
    ax.axvline(thr, color="black", ls="--", lw=1)
    ax.text(thr + 0.01, 1.48, f"threshold {thr:.3f}", fontsize=10, va="center")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No early death", "Early death"])
    ax.set_ylim(-0.5, 1.65); ax.set_xlim(0, 1)
    ax.set_title(title, loc="left", fontsize=12)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(style),
              fontsize=10.5, handletextpad=0.3, columnspacing=1.0)
axes[-1].set_xlabel("Predicted probability of early death")
fig.tight_layout(h_pad=2)
fig.savefig("predicted_probabilities_by_group.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Probabilities per group: median (IQR) and number above the threshold
group_rows = []
for var, groups, labels in (("Sex", sex, ["Men", "Women"]), ("Age group", age_group, AGE_LABELS)):
    for g in labels:
        row = {"Group": g, "variable": var, "Patients (early deaths)":
               f"{int((groups == g).sum())} ({int(((groups == g) & (y_all == 1)).sum())})"}
        for y, lab in ((1, "early death"), (0, "no early death")):
            p = prob_all[(groups == g) & (y_all == y)]
            if len(p):
                q1, q2, q3 = np.percentile(p, [25, 50, 75])
                row[f"Probability, {lab}"] = f"{q2:.2f} ({q1:.2f}–{q3:.2f})"
                row[f"Above threshold, {lab}"] = f"{int((p >= thr).sum())}/{len(p)}"
            else:
                row[f"Probability, {lab}"] = row[f"Above threshold, {lab}"] = "–"
        group_rows.append(row)
groups_tab = pd.DataFrame(group_rows)
groups_tab.to_csv("recall100_probabilities_by_group.csv", index=False)
print(f"\n--- Predicted probabilities ({PROB_MODE}), {model_name} + {fs}, threshold {thr:.3f} ---")
print(groups_tab.to_string(index=False))

# 7. Tables
best_label = f"{CLF[model_name]} + {NAMES.get(fs, fs)}"
main = summary[summary["analysis"] == "main"].sort_values("mean_fpr")

# Cross-validation results of all ten models (main analysis)
t = pd.DataFrame({"Classifier": main["model"].map(CLF),
                  "Text representation": main["feature_set"].map(NAMES),
                  # With sensitivity fixed at 1 per fold, balanced accuracy = 1 - FPR/2
                  "Balanced accuracy\nat 100% recall,\nmean (SD)": [f"{1 - a / 2 + 1e-9:.3f} ({b / 2 + 1e-9:.3f})" for a, b in zip(main["mean_fpr"], main["sd_fpr"])],
                  "FPR at 100%\nrecall, mean (SD)": [f"{a:.3f} ({b:.3f})" for a, b in zip(main["mean_fpr"], main["sd_fpr"])],
                  "AUC-ROC,\nmean (SD)": [f"{a:.3f} ({b:.3f})" for a, b in zip(main["mean_auc"], main["sd_auc"])]})
t.to_csv("table_cv_fpr_auc.csv", index=False)
draw_table(t, TABLE_NO["cv"], "Cross-validated results on the development set (50 splits), ordered by balanced accuracy.",
           "Note. Balanced accuracy and false-positive rate (FPR) at the threshold that detects all events in the "
           "validation fold;\nbecause sensitivity was 1 in every fold, balanced accuracy = 1 \u2212 FPR/2. "
           "LR = logistic regression; RF = random forest. All models include the 18 structured variables.", "table_cv_fpr_auc.png")

# Statistical comparison on the FPR
tt = pd.DataFrame(ttest_rows)
tt["p_corrected_holm"] = holm_adjust(tt["p_corrected"].values)
tt = tt.sort_values("p_corrected")
split_key = lambda k: f"{CLF[k.split('|')[0]]} + {NAMES.get(k.split('|')[1], k.split('|')[1])}"
t = pd.DataFrame({"Compared with": tt["compared_with"].map(split_key),
                  "Mean balanced\naccuracy": (1 - tt["mean_fpr_other"] / 2 + 1e-9).map(f3),
                  "Difference": (tt["mean_diff"] / 2 + 1e-9).map(lambda x: f"{x:+.3f}"),
                  "p": tt["p_corrected"].map(fp), "p (Holm)": tt["p_corrected_holm"].map(fp)})
t.to_csv("table_stats_fpr.csv", index=False)
draw_table(t, TABLE_NO["stats"], f"Best model ({best_label}, balanced accuracy "
           f"{1 - tt['mean_fpr_best'].iloc[0] / 2 + 1e-9:.3f}) compared with the other nine models.",
           "Note. Corrected resampled t-test (Nadeau & Bengio, 2003) over the 50 splits, with Holm "
           "correction for nine comparisons.\nDifference = mean balanced accuracy of the best model minus that "
           "of the compared model; the test on the FPR gives the same p-values.", "table_stats_fpr.png")

# Classification at the main threshold, development set and test set
rows = []
for _, r in cm.iterrows():
    dev = r["set"] == "development_oof"
    m = res[(res["analysis"] == "main") & (res["set"] == "test")].iloc[0]
    rows.append({"Set": "Development\n(out-of-fold)" if dev else "Test",
                 "n (events)": f"{int(r['n'])} ({int(r['events'])})",
                 "AUC-ROC\n(95% CI)": f3(r["AUC"]) if dev else
                 f"{m['AUC']:.3f} ({m['AUC_CI_low']:.2f}–{m['AUC_CI_high']:.2f})",
                 "TP/FN/FP/TN": f"{int(r['TP'])}/{int(r['FN'])}/{int(r['FP'])}/{int(r['TN'])}",
                 "Sensitivity": f2(r["sensitivity"]), "Specificity": f2(r["specificity"]),
                 "Balanced\naccuracy": f2((r["sensitivity"] + r["specificity"]) / 2),
                 "PPV": f2(r["PPV"]), "NPV": f2(r["NPV"])})
t = pd.DataFrame(rows)
t.to_csv("table_test_classification.csv", index=False)
draw_table(t, TABLE_NO["test"], f"Classification by the best model ({best_label}) at threshold {thr:.3f}.",
           "Note. Threshold = minimum of the per-fold Youden thresholds over the 50 splits of the "
           "development set.\nTest-set AUC-ROC with bootstrap 95% confidence interval (2,000 resamples).",
           "table_test_classification.png")

# Predicted probabilities by sex and age group
t = groups_tab.drop(columns="variable").rename(columns={
    "Patients (early deaths)": "Patients\n(early deaths)",
    "Probability, early death": "Probability,\nearly death", "Probability, no early death": "Probability,\nno early death",
    "Above threshold, early death": "Above threshold,\nearly death",
    "Above threshold, no early death": "Above threshold,\nno early death"})
draw_table(t, TABLE_NO["groups"], f"Out-of-fold predicted probabilities of the best model by sex and age group.",
           f"Note. Probability = median (IQR) of the predicted probability; above threshold = number of patients "
           f"with a probability\n≥ {thr:.3f}. Sex and age were not used as model inputs. All 145 patients, "
           f"repeated stratified 5-fold cross-validation.", "table_probabilities_by_group.png")

# Sensitivity analyses: best model in the main analysis, A and B
rows = []
for label, sz in sizes.items():
    sm = summary[(summary["analysis"] == label) & (summary["model"] == model_name) & (summary["feature_set"] == fs)].iloc[0]
    tr = res[(res["analysis"] == label) & (res["threshold_rule"] == MAIN_RULE) & (res["set"] == "test")].iloc[0]
    rows.append({"Analysis": "Main analysis" if label == "main" else label, "Excluded": sz["excluded"],
                 "Development,\nn (events)": f"{sz['n_dev']} ({sz['e_dev']})",
                 "Test,\nn (events)": f"{sz['n_test']} ({sz['e_test']})",
                 "CV balanced\naccuracy": f3(1 - sm["mean_fpr"] / 2 + 1e-9), "CV AUC-ROC": f3(sm["mean_auc"]),
                 "Test AUC-ROC\n(95% CI)": f"{tr['AUC']:.3f} ({tr['AUC_CI_low']:.2f}–{tr['AUC_CI_high']:.2f})",
                 "Threshold": f3(tr["threshold"]),
                 "TP/FN/FP/TN": f"{int(tr['TP'])}/{int(tr['FN'])}/{int(tr['FP'])}/{int(tr['TN'])}"})
t = pd.DataFrame(rows)
t.to_csv("table_sensitivity_fpr.csv", index=False)
draw_table(t, TABLE_NO["sens"], f"Sensitivity analyses for the best model ({best_label}).",
           "Note. A = without the deceased patients without a recorded year of diagnosis or death; B = A and "
           "without the surviving\npatients diagnosed in 2024 or later. Same split and folds in all analyses; "
           "CV = mean over the 50 splits; balanced accuracy at 100% recall.", "table_sensitivity_fpr.png")

# Appendix: FPR and AUC-ROC of all ten models in the three analyses
wide = summary.pivot_table(index=["model", "feature_set"], columns="analysis",
                           values=["mean_fpr", "mean_auc"]).reset_index()
wide = wide.sort_values(("mean_fpr", "main"))
t = pd.DataFrame({"Classifier": wide["model"].map(CLF).values,
                  "Text representation": wide["feature_set"].map(NAMES).values})
for m_, lab in (("mean_fpr", "Balanced accuracy"), ("mean_auc", "AUC-ROC")):
    for a in ANALYSES:
        v = wide[(m_, a)]
        v = 1 - v / 2 + 1e-9 if m_ == "mean_fpr" else v
        t[f"{lab}\n{'main' if a == 'main' else a}"] = v.map(f3).values
t.to_csv("table_sensitivity_all_models_fpr.csv", index=False)
draw_table(t, TABLE_NO["sens_all"], "Cross-validated balanced accuracy at 100% recall and AUC-ROC of all models in the "
           "main analysis and sensitivity analyses A and B.",
           "Note. Mean over the 50 splits. LR = logistic regression; RF = random forest.",
           "table_sensitivity_all_models_fpr.png")

# Appendix: the threshold rules compared (main analysis)
rows = []
for rule in RULE_NAMES:
    d = res[(res["analysis"] == "main") & (res["threshold_rule"] == rule)].set_index("set")
    rows.append({"Threshold rule": RULE_NAMES[rule], "Threshold": f3(d.loc["test", "threshold"]),
                 "Development\nTP/FN/FP/TN": "/".join(str(int(d.loc["development_oof", k])) for k in ("TP", "FN", "FP", "TN")),
                 "Test\nTP/FN/FP/TN": "/".join(str(int(d.loc["test", k])) for k in ("TP", "FN", "FP", "TN")),
                 "Test,\nflagged (%)": f"{d.loc['test', 'flagged_pct']:.0f}"})
t = pd.DataFrame(rows)
t.to_csv("table_threshold_rules.csv", index=False)
draw_table(t, TABLE_NO["rules"], f"Classification by the best model ({best_label}) with different threshold rules.",
           "Note. Per-fold thresholds from the 50 splits of the development set. Flagged = patients classified "
           "as high risk.", "table_threshold_rules.png")

print("\nSaved in", os.getcwd())
for f in ("recall100_cv_per_split.csv", "recall100_cv_summary.csv", "recall100_stat_tests.csv",
          "recall100_test_results.csv", "recall100_confusion_metrics.csv",
          "recall100_probabilities_by_group.csv", "predicted_probabilities_by_group.png",
          "table_cv_fpr_auc.png", "table_stats_fpr.png", "table_test_classification.png",
          "table_probabilities_by_group.png", "table_sensitivity_fpr.png",
          "table_sensitivity_all_models_fpr.png", "table_threshold_rules.png"):
    print("  ", f, "OK" if os.path.exists(f) else "MISSING")
