import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# All tables (1-8, A1-A2, B1-B2, C1-C3) and figures (1-7) of the thesis, in one run.
# Made from the aggregated output of model_selection_threshold.py and baseline_structured.py,
# so the tables can be remade without rerunning the analysis.
# Only Table 3 reads the data file, and only to count patients per set.
MAIN_RULE = "youden_min"   # minimum over the folds of the per-fold Youden threshold

ANALYSES = ["main", "A", "B"]
N_PATIENTS = 145
# Table numbers in the thesis (change here if the numbering changes)
TABLE_NO = {"vars": "1", "reps": "2", "split": "3", "cv": "4", "stats": "5", "test": "6",
            "groups": "7", "sens": "8", "missing": "A1", "items": "A2", "settings": "B1", "software": "B2",
            "sens_all": "C1", "rules": "C2", "baseline": "C3"}
DATA_FILE = "data_with_mortality_label.csv"   # only for Table 3 (counts per set)
MISSING_FILE = "eda_missing_values.csv"       # from eda_by_outcome.py, for Table A1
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

def holm_adjust(pvals):
    """Holm step-down adjustment (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m, adj, running_max = len(p), np.empty(len(p)), 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adj[idx] = min(running_max, 1.0)
    return adj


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



# Baseline with only the structured variables (from baseline_structured.py; skipped if not present)
BASELINE_SPLITS_FILE = "baseline_cv_per_split.csv"
BASELINE_TESTS_FILE = "baseline_vs_text_tests.csv"
NAMES["structured_only"] = "None (structured only)"

# 1. Read the aggregated results
# Means and SDs are recomputed from the per-split results, so that rounding is the same in every table
sp = pd.read_csv("recall100_cv_per_split.csv")
summary = (sp.groupby(["analysis", "model", "feature_set"])
           .agg(mean_fpr=("fpr_at_full_recall", "mean"), sd_fpr=("fpr_at_full_recall", "std"),
                mean_auc=("auc", "mean"), sd_auc=("auc", "std"))
           .reset_index())
res = pd.read_csv("recall100_test_results.csv")
ttest_rows = pd.read_csv("recall100_stat_tests.csv").drop(columns="p_corrected_holm").to_dict("records")
groups_tab = pd.read_csv("recall100_probabilities_by_group.csv")
cm = res[(res["analysis"] == "main") & (res["threshold_rule"] == MAIN_RULE)]

# Best model of the main analysis = lowest mean FPR, i.e. highest balanced accuracy
best = summary[summary["analysis"] == "main"].sort_values("mean_fpr").iloc[0]
model_name, fs = best["model"], best["feature_set"]
thr = cm["threshold"].iloc[0]

# Sizes per analysis, from the test-result file
sizes = {}
for label in ANALYSES:
    d = res[(res["analysis"] == label) & (res["threshold_rule"] == MAIN_RULE)].set_index("set")
    n_dev, n_test = int(d.loc["development_oof", "n"]), int(d.loc["test", "n"])
    sizes[label] = dict(excluded=N_PATIENTS - n_dev - n_test, n_dev=n_dev,
                        e_dev=int(d.loc["development_oof", "events"]),
                        n_test=n_test, e_test=int(d.loc["test", "events"]))

best_label = f"{CLF[model_name]} + {NAMES.get(fs, fs)}"
main = summary[summary["analysis"] == "main"].sort_values("mean_fpr")


# 2. Tables
# Table 1: structured variables used as model input (the three empty variables are excluded)
t = pd.DataFrame({"Group": ["B symptoms", "CRAB criteria", "CT findings", "M-protein", "Free light chains",
                            "Plasma cells", "Performance status", "Year of diagnosis"],
                  "Variables": ["bsymp, bsymp_fever, bsymp_nightsweats, bsymp_weightloss",
                                "crab_c, crab_r, crab_a, crab_b", "ctkahler, ctkahler_blesions", "mprotein",
                                "vlk_kappa, vlk_lam, vlkratio", "plasmacelperc_bm, plasmacelperc_per",
                                "whoscore", "diagy"]})
t.to_csv(f"new_table_{TABLE_NO['vars']}.csv", index=False)
draw_table(t, TABLE_NO["vars"], "Structured variables used as model input.",
           "Note. 18 variables. mprotein_comment, iftper_report and iftliq_report were extracted but contained "
           "no values and were excluded.", f"new_table_{TABLE_NO['vars']}.png")

# Table 2: text representations
t = pd.DataFrame({"Representation": ["TF-IDF", "GloVe", "Word2Vec", "ClinicalBERT", "MedRoBERTa.nl"],
                  "Model": ["scikit-learn TfidfVectorizer", "glove-wiki-gigaword-100", "word2vec-google-news-300",
                            "emilyalsentzer/Bio_ClinicalBERT", "CLTL/MedRoBERTa.nl"],
                  "Training data": ["Study data", "English", "English", "English (clinical)", "Dutch (clinical)"],
                  "Dimensions": ["\u2264 500", "100", "300", "768", "768"],
                  "Patient vector": ["TF-IDF weights, vocabulary\nfitted on the training data",
                                     "Mean of the word vectors", "Mean of the word vectors",
                                     "First-token embedding\nof the last layer",
                                     "First-token embedding\nof the last layer"]})
t.to_csv(f"new_table_{TABLE_NO['reps']}.csv", index=False)
draw_table(t, TABLE_NO["reps"], "Text representations.",
           "Note. Each representation was concatenated with the 18 structured variables. Transformer input was "
           "truncated at 128 tokens;\nthe models were used as frozen feature extractors.",
           f"new_table_{TABLE_NO['reps']}.png")

# Table 3: development and test set (aggregated counts from the data file)
if os.path.exists(DATA_FILE):
    d = pd.read_csv(DATA_FILE)
    male = d["gender"].astype(str).str.strip().str.lower().str.startswith("m")
    rows = []
    for name, m in [("Development", d["set"] == "development"), ("Test", d["set"] == "test"),
                    ("Total", d["set"].notna())]:
        n, e, k = int(m.sum()), int(d.loc[m, "event_within_window"].sum()), int((m & male).sum())
        rows.append({"Set": name, "Patients": n, "Events, n (%)": f"{e} ({100 * e / n:.1f}%)",
                     "Male, n (%)": f"{k} ({100 * k / n:.1f}%)", "Female, n (%)": f"{n - k} ({100 * (n - k) / n:.1f}%)"})
    t = pd.DataFrame(rows)
    t.to_csv(f"new_table_{TABLE_NO['split']}.csv", index=False)
    draw_table(t, TABLE_NO["split"], "Development and test set.",
               "Note. Stratified 80/20 split on the outcome (seed 42).", f"new_table_{TABLE_NO['split']}.png")
else:
    print(f"Table {TABLE_NO['split']} skipped: {DATA_FILE} not found")

# Table A1: missing or "not done" values per variable
if os.path.exists(MISSING_FILE):
    t = pd.read_csv(MISSING_FILE)
    t.columns = ["Variable", "Missing or not done, n", "Missing or not done, %"]
    t["Missing or not done, %"] = t["Missing or not done, %"].map(lambda x: f"{x:.1f}")
    t.to_csv(f"new_table_{TABLE_NO['missing']}.csv", index=False)
    draw_table(t, TABLE_NO["missing"], "Missing or \"not done\" values per variable (n = 145).",
               "Note. The codes \u221299 and \u22129 (and \u221295 and \u221298 for M-protein) were counted as missing.",
               f"new_table_{TABLE_NO['missing']}.png")
else:
    print(f"Table {TABLE_NO['missing']} skipped: {MISSING_FILE} not found")

# Table A2: data items extracted from the MDO reports, by topic
A2_ROWS = [
    ("1. Patient characteristics", "Sex", "Categorical (male/female)"),
    ("", "Age at diagnosis", "Numeric (years)"),
    ("", "Year of diagnosis (diagy)", "Numeric (year)"),
    ("2. Diagnosis", "Multiple myeloma confirmed (myeloma)", "Binary (yes/no)"),
    ("", "Diagnosis description (diagfree)", "Free text"),
    ("3. B symptoms", "Any B symptoms (bsymp)", "Binary (yes/no)"),
    ("", "Fever (bsymp_fever)", "Binary (yes/no)"),
    ("", "Night sweats (bsymp_nightsweats)", "Binary (yes/no)"),
    ("", "Weight loss (bsymp_weightloss)", "Binary (yes/no)"),
    ("4. CRAB criteria", "Hypercalcaemia (crab_c)", "Binary (yes/no)"),
    ("", "Renal insufficiency (crab_r)", "Binary (yes/no)"),
    ("", "Anaemia (crab_a)", "Binary (yes/no)"),
    ("", "Bone lesions (crab_b)", "Binary (yes/no)"),
    ("5. Imaging", "CT for myeloma performed (ctkahler)", "Binary (yes/no)"),
    ("", "Bone lesions on CT (ctkahler_blesions)", "Binary (yes/no)"),
    ("6. Laboratory", "M-protein (mprotein)", "Numeric (g/L)"),
    ("", "M-protein comment (mprotein_comment)", "Free text"),
    ("", "Immunofixation (iftper_report)", "Free text"),
    ("", "Immunofixation (iftliq_report)", "Free text"),
    ("", "Free light chain kappa (vlk_kappa)", "Numeric (mg/L)"),
    ("", "Free light chain lambda (vlk_lam)", "Numeric (mg/L)"),
    ("", "Free light chain ratio (vlkratio)", "Numeric"),
    ("", "Plasma cells in bone marrow (plasmacelperc_bm)", "Numeric (%)"),
    ("", "Plasma cells in peripheral blood (plasmacelperc_per)", "Numeric (%)"),
    ("7. Performance status", "WHO performance score (whoscore)", "Ordinal (0\u20134)"),
    ("8. Cytogenetics", "Cytogenetic findings (cytogen)", "Free text"),
    ("9. Treatment", "Treatment plan (treatment_freetext)", "Free text"),
    ("10. MDO assessment", "Comment of the multidisciplinary team (mmcomment)", "Free text"),
    ("11. Outcome", "Vital status", "Categorical (alive/deceased)"),
    ("", "Year of death", "Numeric (year)"),
]
t = pd.DataFrame(A2_ROWS, columns=["Item topic", "Data item", "Input type"])
t.to_csv(f"new_table_{TABLE_NO['items']}.csv", index=False)
draw_table(t, TABLE_NO["items"], "List of data items extracted from the MDO reports, by topic.",
           "", f"new_table_{TABLE_NO['items']}.png")

# Table B1: settings, all fixed in advance
t = pd.DataFrame({"Component": ["Logistic regression", "Random forest", "TF-IDF", "Transformers",
                                "80/20 split", "Cross-validation", "Model selection", "Threshold",
                                "Statistical comparison", "Baseline", "Test-set interval"],
                  "Setting": ["L2 penalty, C = 0.1, balanced class weights, max. 1,000 iterations",
                              "100 trees, max. depth 3, min. 5 samples per leaf, balanced class weights",
                              "max. 500 features, vocabulary fitted per training fold",
                              "frozen, input truncated at 128 tokens, first-token embedding",
                              "stratified on the outcome, seed 42",
                              "repeated stratified 5-fold, 10 repeats (50 splits), seed 42",
                              "highest mean balanced accuracy at 100% recall",
                              "lowest per-fold Youden threshold over the 50 splits",
                              "corrected resampled t-test, Holm correction",
                              "structured variables only, same splits and settings",
                              "bootstrap percentile interval, 2,000 resamples, seed 0"]})
t.to_csv(f"new_table_{TABLE_NO['settings']}.csv", index=False)
draw_table(t, TABLE_NO["settings"], "Settings of all models and procedures.",
           "Note. All values were fixed in advance; no hyperparameters were tuned. Settings not listed are the library defaults.", f"new_table_{TABLE_NO['settings']}.png")

# Table B2: software versions (printed by versions.py), what they were used for and the reference
t = pd.DataFrame({"Software": ["Python", "pandas", "NumPy", "scikit-learn", "SciPy", "gensim", "PyTorch",
                               "Hugging Face Transformers", "Matplotlib"],
                  "Version": ["3.10.12", "2.3.3", "2.2.6", "1.7.2", "1.15.3", "4.4.0", "2.14.0", "5.17.0", "3.10.9"],
                  "Used for": ["Programming language", "Data handling", "Numerical computation",
                               "Preprocessing, TF-IDF, classifiers,\ncross-validation, metrics",
                               "Statistical tests", "GloVe and Word2Vec embeddings",
                               "Running the transformer models", "ClinicalBERT and MedRoBERTa.nl", "Figures"],
                  "Reference": ["Van Rossum & Drake (2009)", "McKinney (2010)", "Harris et al. (2020)",
                                "Pedregosa et al. (2011)", "Virtanen et al. (2020)", "\u0158eh\u016f\u0159ek & Sojka (2010)",
                                "Paszke et al. (2019)", "Wolf et al. (2020)", "Hunter (2007)"]})
t.to_csv(f"new_table_{TABLE_NO['software']}.csv", index=False)
draw_table(t, TABLE_NO["software"], "Software and versions.", "", f"new_table_{TABLE_NO['software']}.png")

# Table 4: cross-validation results of all ten models (main analysis), plus the structured-only baseline
t4 = main.copy()
if os.path.exists(BASELINE_SPLITS_FILE):
    bsp = pd.read_csv(BASELINE_SPLITS_FILE)
    bsum = (bsp[bsp["analysis"] == "main"].groupby(["model", "feature_set"])
            .agg(mean_fpr=("fpr_at_full_recall", "mean"), sd_fpr=("fpr_at_full_recall", "std"),
                 mean_auc=("auc", "mean"), sd_auc=("auc", "std")).reset_index())
    t4 = pd.concat([t4, bsum], ignore_index=True).sort_values("mean_fpr")
else:
    print("Baseline rows skipped: baseline_cv_per_split.csv not found")
t = pd.DataFrame({"Classifier": t4["model"].map(CLF).values,
                  "Text representation": t4["feature_set"].map(NAMES).values,
                  # With sensitivity fixed at 1 per fold, balanced accuracy = 1 - FPR/2
                  "Balanced accuracy\nat 100% recall,\nmean (SD)": [f"{1 - a / 2 + 1e-9:.3f} ({b / 2 + 1e-9:.3f})" for a, b in zip(t4["mean_fpr"], t4["sd_fpr"])],
                  "FPR at 100%\nrecall, mean (SD)": [f"{a:.3f} ({b:.3f})" for a, b in zip(t4["mean_fpr"], t4["sd_fpr"])],
                  "AUC-ROC,\nmean (SD)": [f"{a:.3f} ({b:.3f})" for a, b in zip(t4["mean_auc"], t4["sd_auc"])]})
t.to_csv(f"new_table_{TABLE_NO['cv']}.csv", index=False)
draw_table(t, TABLE_NO["cv"], "Cross-validated results on the development set (50 splits), ordered by balanced accuracy.",
           "Note. Balanced accuracy and false-positive rate (FPR) at the threshold that detects all events in the "
           "validation fold;\nbecause sensitivity was 1 in every fold, balanced accuracy = 1 \u2212 FPR/2.\n"
           "LR = logistic regression; RF = random forest. All models include the 18 structured variables;\n"
           "None (structured only) = baseline without text.", f"new_table_{TABLE_NO['cv']}.png")

# Table C3: each text model against the structured-only baseline of the same classifier
if os.path.exists(BASELINE_TESTS_FILE):
    bt = pd.read_csv(BASELINE_TESTS_FILE).sort_values(["model", "diff_ba"], ascending=[True, False])
    base_ba = bt.groupby("model")["ba_base"].first()
    t = pd.DataFrame({"Classifier": bt["model"].map(CLF).values,
                      "Text representation": bt["feature_set"].map(NAMES).values,
                      "Balanced accuracy,\ntext model": [f3(v + 1e-9) for v in bt["ba_text"]],
                      "Difference with\nbaseline": [f"{v + 1e-9:+.3f}".replace("-", "\u2212") for v in bt["diff_ba"]],
                      "p": [fp(v) for v in bt["p_ba"]],
                      "p (Holm)": [fp(v) for v in bt["p_ba_holm"]],
                      "AUC-ROC difference\nwith baseline": [f"{v + 1e-9:+.3f}".replace("-", "\u2212") for v in bt["diff_auc"]],
                      "p (Holm),\nAUC-ROC": [fp(v) for v in bt["p_auc_holm"]]})
    t.to_csv(f"new_table_{TABLE_NO['baseline']}.csv", index=False)
    draw_table(t, TABLE_NO["baseline"], "Each text model compared with the structured-only baseline of the same classifier.",
               f"Note. Main analysis, 50 cross-validation splits. Baseline balanced accuracy: LR {base_ba['LogReg']:.3f}, "
               f"RF {base_ba['RF']:.3f}. Difference = text model minus baseline.\np-values from the corrected resampled "
               "t-test (Nadeau & Bengio, 2003), with Holm correction over the ten comparisons.",
               f"new_table_{TABLE_NO['baseline']}.png")
else:
    print("Table C3 skipped: baseline_vs_text_tests.csv not found")

# Table 5: best model against the other nine
# The test was done on the FPR; balanced accuracy = 1 - FPR/2 gives the same p-values
tt = pd.DataFrame(ttest_rows)
tt["p_corrected_holm"] = holm_adjust(tt["p_corrected"].values)
tt = tt.sort_values("p_corrected")
split_key = lambda k: f"{CLF[k.split('|')[0]]} + {NAMES.get(k.split('|')[1], k.split('|')[1])}"
t = pd.DataFrame({"Compared with": tt["compared_with"].map(split_key),
                  "Mean balanced\naccuracy": (1 - tt["mean_fpr_other"] / 2 + 1e-9).map(f3),
                  "Difference": (tt["mean_diff"] / 2 + 1e-9).map(lambda x: f"{x:+.3f}"),
                  "p": tt["p_corrected"].map(fp), "p (Holm)": tt["p_corrected_holm"].map(fp)})
t.to_csv(f"new_table_{TABLE_NO['stats']}.csv", index=False)
draw_table(t, TABLE_NO["stats"], f"Best model ({best_label}, balanced accuracy "
           f"{1 - tt['mean_fpr_best'].iloc[0] / 2 + 1e-9:.3f}) compared with the other nine models.",
           "Note. Corrected resampled t-test (Nadeau & Bengio, 2003) over the 50 splits, with Holm "
           "correction for nine comparisons.\nDifference = mean balanced accuracy of the best model minus that "
           "of the compared model; the test on the FPR gives the same p-values.", f"new_table_{TABLE_NO['stats']}.png")

# Table 6: classification at the main threshold, development set and test set
rows = []
for _, r in cm.iterrows():
    dev = r["set"] == "development_oof"
    m = res[(res["analysis"] == "main") & (res["set"] == "test")].iloc[0]
    rows.append({"Set": "Development\n(out-of-fold)" if dev else "Test",
                 "n (events)": f"{int(r['n'])} ({int(r['events'])})",
                 "AUC-ROC\n(95% CI)": f3(r["AUC"]) if dev else
                 f"{m['AUC']:.3f} ({m['AUC_CI_low']:.2f}–{m['AUC_CI_high']:.2f})",
                 "Balanced\naccuracy": f2((r["sensitivity"] + r["specificity"]) / 2),
                 "Sensitivity": f2(r["sensitivity"]), "Specificity": f2(r["specificity"]),
                 "PPV": f2(r["PPV"]), "NPV": f2(r["NPV"])})
t = pd.DataFrame(rows)
t.to_csv(f"new_table_{TABLE_NO['test']}.csv", index=False)
draw_table(t, TABLE_NO["test"], f"Classification by the best model ({best_label}) at threshold {thr:.3f}.",
           "Note. Threshold = minimum of the per-fold Youden thresholds over the 50 splits of the "
           "development set.\nTest-set AUC-ROC with bootstrap 95% confidence interval (2,000 resamples). "
           "PPV = positive predictive value;\nNPV = negative predictive value. Counts per cell: Figure 6.", f"new_table_{TABLE_NO['test']}.png")

# Table 7: predicted probabilities by sex and age group
t = groups_tab.drop(columns="variable").rename(columns={
    "Patients (early deaths)": "Patients\n(early deaths)",
    "Probability, early death": "Probability,\nearly death", "Probability, no early death": "Probability,\nno early death",
    "Above threshold, early death": "Above threshold,\nearly death",
    "Above threshold, no early death": "Above threshold,\nno early death"})
draw_table(t, TABLE_NO["groups"], f"Out-of-fold predicted probabilities of the best model by sex and age group.",
           f"Note. Probability = median (IQR) of the predicted probability; above threshold = number of patients "
           f"with a probability\n≥ {thr:.3f}. Sex and age were not used as model inputs. All 145 patients, "
           f"repeated stratified 5-fold cross-validation.", f"new_table_{TABLE_NO['groups']}.png")

# Table 8: sensitivity analyses, best model in the main analysis, A and B
rows, thr_txt = [], []
for label, sz in sizes.items():
    sm = summary[(summary["analysis"] == label) & (summary["model"] == model_name) & (summary["feature_set"] == fs)].iloc[0]
    tr = res[(res["analysis"] == label) & (res["threshold_rule"] == MAIN_RULE) & (res["set"] == "test")].iloc[0]
    sens_t, spec_t = tr["TP"] / (tr["TP"] + tr["FN"]), tr["TN"] / (tr["TN"] + tr["FP"])
    rows.append({"Analysis": "Main analysis" if label == "main" else label,
                 "Development / test,\nn (events)": f"{sz['n_dev']} ({sz['e_dev']}) / {sz['n_test']} ({sz['e_test']})",
                 "CV balanced\naccuracy": f3(1 - sm["mean_fpr"] / 2 + 1e-9), "CV AUC-ROC": f3(sm["mean_auc"]),
                 "Test balanced\naccuracy": f"{(sens_t + spec_t) / 2 + 1e-9:.2f}",
                 "Test AUC-ROC\n(95% CI)": f"{tr['AUC']:.3f} ({tr['AUC_CI_low']:.2f}–{tr['AUC_CI_high']:.2f})"})
    thr_txt.append(f3(tr["threshold"]))
t = pd.DataFrame(rows)
t.to_csv(f"new_table_{TABLE_NO['sens']}.csv", index=False)
draw_table(t, TABLE_NO["sens"], f"Sensitivity analyses for the best model ({best_label}).",
           f"Note. A = without the {sizes['A']['excluded']} deceased patients without a recorded year of diagnosis or death; "
           f"B = A and without the\n{sizes['B']['excluded'] - sizes['A']['excluded']} surviving patients diagnosed in 2024 or later. "
           f"Same split and folds in all analyses; CV = mean over the 50 splits;\nbalanced accuracy at 100% recall. "
           f"Thresholds: {thr_txt[0]} (main), {thr_txt[1]} (A) and {thr_txt[2]} (B). Counts per cell: Figure 6 (main analysis).",
           f"new_table_{TABLE_NO['sens']}.png")

# Table C1: balanced accuracy and AUC-ROC of all ten models in the three analyses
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
t.to_csv(f"new_table_{TABLE_NO['sens_all']}.csv", index=False)
draw_table(t, TABLE_NO["sens_all"], "Cross-validated balanced accuracy at 100% recall and AUC-ROC of all models in the "
           "main analysis and sensitivity analyses A and B.",
           "Note. Mean over the 50 splits. LR = logistic regression; RF = random forest.",
           f"new_table_{TABLE_NO['sens_all']}.png")

# Table C2: the threshold rules compared (main analysis)
rows = []
for rule in RULE_NAMES:
    d = res[(res["analysis"] == "main") & (res["threshold_rule"] == rule)].set_index("set")
    rows.append({"Threshold rule": RULE_NAMES[rule], "Threshold": f3(d.loc["test", "threshold"]),
                 "Development\nTP/FN/FP/TN": "/".join(str(int(d.loc["development_oof", k])) for k in ("TP", "FN", "FP", "TN")),
                 "Test\nTP/FN/FP/TN": "/".join(str(int(d.loc["test", k])) for k in ("TP", "FN", "FP", "TN")),
                 "Test,\nflagged (%)": f"{d.loc['test', 'flagged_pct']:.0f}"})
t = pd.DataFrame(rows)
t.to_csv(f"new_table_{TABLE_NO['rules']}.csv", index=False)
draw_table(t, TABLE_NO["rules"], f"Classification by the best model ({best_label}) with different threshold rules.",
           "Note. Per-fold thresholds from the 50 splits of the development set. Flagged = patients classified "
           "as high risk.", f"new_table_{TABLE_NO['rules']}.png")



# 3. Figures
# Figure 6: confusion matrices at the main threshold
HATCH_ERRORS = "test_only"   # hatch the misclassified cells: "test_only", "both" or "none"
with plt.rc_context({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 12}):
    cm = pd.read_csv("recall100_confusion_metrics.csv").set_index("set")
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
    fig.savefig("new_figure_6.png", dpi=300, facecolor="white")
    plt.close(fig)



# Figure 5: balanced accuracy at 100% recall of all 10 models over the 50 splits (main analysis)
# Dotted line = chance level: with two events per fold and a random ranking, about 2/3
NAMES_FIG = {"numeric_tfidf": "TF-IDF", "glove": "GloVe", "word2vec": "Word2Vec",
             "clinicalbert": "ClinicalBERT", "medroberta_nl": "MedRoBERTa.nl"}
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
LR_C, RF_C = "#404040", "#bdbdbd"
f5 = sp[sp["analysis"] == "main"].dropna(subset=["fpr_at_full_recall"]).copy()
f5["ba"] = 1 - f5["fpr_at_full_recall"] / 2
lr = f5[f5["model"] == "LogReg"]
rf = f5[f5["model"] != "LogReg"]
with plt.rc_context({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 12, "axes.edgecolor": "black", "axes.linewidth": 0.8}):
    order = lr.groupby("feature_set")["ba"].mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    for i, fs_ in enumerate(order):
        for off, data, color in ((-0.19, lr, LR_C), (0.19, rf, RF_C)):
            vals = data.loc[data["feature_set"] == fs_, "ba"].values
            kw = dict(positions=[i + off], widths=0.32, patch_artist=True, manage_ticks=False,
                      flierprops=dict(marker="o", ms=3.5, mfc="white", mec="black", mew=0.7),
                      medianprops=dict(color="black" if color == RF_C else "white", lw=1.6),
                      whiskerprops=dict(color="black", lw=0.9), capprops=dict(color="black", lw=0.9),
                      boxprops=dict(facecolor=color, edgecolor="black", lw=0.9))
            try:
                ax.boxplot([vals], orientation="horizontal", **kw)
            except TypeError:
                ax.boxplot([vals], vert=False, **kw)
            ax.plot(vals.mean(), i + off, marker="D", ms=5, color="white", mec="black", mew=0.9, zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES_FIG.get(f, f) for f in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.axvline(2 / 3, color="black", ls=":", lw=1)
    ax.set_xlim(0.45, 1.02); ax.set_xticks(np.arange(0.5, 1.01, 0.1))
    ax.set_xlabel("Balanced accuracy at 100% recall"); ax.set_ylabel("Text representation")
    ax.legend(handles=[Patch(facecolor=LR_C, edgecolor="black", label="Logistic regression"),
                       Patch(facecolor=RF_C, edgecolor="black", label="Random forest"),
                       Line2D([], [], marker="D", ls="", mfc="white", mec="black", label="Mean"),
                       Line2D([], [], color="black", ls=":", label="Chance level (≈ 0.67)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=10.5)
    fig.tight_layout()
    fig.savefig("new_figure_5.png", dpi=300, facecolor="white")
    plt.close(fig)

# Figures 1-4 come from their own scripts, Figure 7 from model_selection_threshold.py;
# they are run here (if present) and copied under the figure number
import runpy, shutil
OTHER_FIGURES = {1: ("methodology_pipeline.py", "methodology_pipeline.png"),
                 2: ("eda_max_survival_histogram.py", "eda_max_survival_histogram.png"),
                 3: ("eda_by_outcome.py", "eda_binary_by_outcome.png"),
                 4: ("eda_by_outcome.py", "eda_numeric_by_outcome.png"),
                 7: (None, "predicted_probabilities_by_group.png")}
done = set()
for n, (script, png) in OTHER_FIGURES.items():
    if script and script not in done and os.path.exists(script):
        try:
            with plt.rc_context():
                runpy.run_path(script, run_name="__main__")
            plt.close("all")
        except Exception as e:
            print(f"Figure {n}: {script} failed ({e})")
        done.add(script)
    if os.path.exists(png):
        shutil.copy(png, f"new_figure_{n}.png")
    else:
        print(f"Figure {n} skipped: {png} not found" + ("" if script else " (run model_selection_threshold.py)"))

print("Saved in", os.getcwd())
for f in [f"new_table_{n}.png" for n in TABLE_NO.values()] + [f"new_figure_{n}.png" for n in range(1, 8)]:
    print("  ", f, "OK" if os.path.exists(f) else "MISSING")
