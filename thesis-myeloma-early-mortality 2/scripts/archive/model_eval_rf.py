import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

DATA_FILE = "data_with_mortality_label.csv"
FOLDS_FILE = "repeated_cv_fold_assignments.csv"
TARGET_COL = "event_within_window"
TEXT_COL = "combined_text"   # mmcomment, diagfree, cytogen and treatment_freetext combined
NUMERIC_COLS = ["bsymp", "crab_c", "crab_r", "crab_a", "crab_b",
                "diagy", "mprotein", "vlkratio", "mprotein_comment",
                "whoscore", "plasmacelperc_bm", "plasmacelperc_per",
                "bsymp_fever", "bsymp_nightsweats", "bsymp_weightloss",
                "ctkahler", "ctkahler_blesions", "vlk_lam", "vlk_kappa",
                "iftper_report", "iftliq_report"]
# The field "treatment given" is not used: it is only known after diagnosis (leakage)

# Embeddings from 2_extract_features.py, in the same row order as DATA_FILE
EMBEDDING_FILES = {
    "glove": "X_glove.npy",
    "word2vec": "X_w2v.npy",
    "clinicalbert": "X_cbert.npy",
    "medroberta_nl": "X_medroberta_nl.npy",
}

# Settings fixed in advance (not tuned): shallow trees and at least 5 patients per leaf,
# because with so few events overfitting is the main risk.
RF_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
)

df = pd.read_csv(DATA_FILE)
fold_df = pd.read_csv(FOLDS_FILE)

df[TEXT_COL] = df[TEXT_COL].fillna("")
for c in NUMERIC_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Exclude variables without any observed value
# (mprotein_comment, iftper_report and iftliq_report are empty for all patients)
EMPTY_COLS = [c for c in NUMERIC_COLS if df[c].isna().all()]
NUMERIC_COLS = [c for c in NUMERIC_COLS if c not in EMPTY_COLS]
print(f"Excluded, no observed value: {EMPTY_COLS}")
print(f"Structured variables used: {len(NUMERIC_COLS)}")

# Check: cross-validation uses only the development set; the test set is not used here
dev_rows = set(fold_df["row_index"])
if "set" in df.columns:
    test_rows = set(df.index[df["set"] == "test"])
    assert not dev_rows & test_rows, "Test patients found in the CV folds -- re-run 1_prep_data.py"
    print(f"CV uses {len(dev_rows)} development patients; {len(test_rows)} test patients are never used here.")
else:
    print("WARNING: no 'set' column in the data -- re-run 1_prep_data.py for the 80/20 split.")

EMBEDDINGS = {}
for name, path in EMBEDDING_FILES.items():
    try:
        arr = np.load(path)
        if arr.shape[0] != len(df):
            print(f"WARNING: {path} has {arr.shape[0]} rows but {DATA_FILE} has "
                  f"{len(df)} rows -- these must match row-for-row. Skipping {name}.")
            continue
        EMBEDDINGS[name] = arr
        print(f"Loaded {name}: {path} {arr.shape}")
    except FileNotFoundError:
        print(f"Skipping {name}: {path} not found.")

FEATURE_SETS = ["numeric_tfidf"] + list(EMBEDDINGS.keys())


def build_features(feature_set_name, train_df, val_df, train_idx, val_idx):
    """Same as in model_eval_lr.py: imputation, scaling and the TF-IDF vocabulary are
    fitted on the training rows of each split only, to avoid data leakage."""

    num_pipe = SimpleImputer(strategy="median")
    X_num_train = num_pipe.fit_transform(train_df[NUMERIC_COLS])
    X_num_val = num_pipe.transform(val_df[NUMERIC_COLS])
    scaler = StandardScaler()
    X_num_train = scaler.fit_transform(X_num_train)
    X_num_val = scaler.transform(X_num_val)

    if feature_set_name == "numeric_tfidf":
        tfidf = TfidfVectorizer(max_features=500)
        X_text_train = tfidf.fit_transform(train_df[TEXT_COL]).toarray()
        X_text_val = tfidf.transform(val_df[TEXT_COL]).toarray()
        return np.hstack([X_num_train, X_text_train]), np.hstack([X_num_val, X_text_val])

    elif feature_set_name in EMBEDDINGS:
        emb = EMBEDDINGS[feature_set_name]
        return (np.hstack([X_num_train, emb[train_idx]]),
                np.hstack([X_num_val, emb[val_idx]]))

    else:
        raise ValueError(f"Unknown feature set: {feature_set_name}")


n_splits = fold_df[["repeat_id", "fold_id"]].drop_duplicates().shape[0]
print(f"\nEvaluating {len(FEATURE_SETS)} feature sets (Random Forest) across "
      f"{n_splits} (repeat, fold) splits...\n")

all_results = []

for feature_set_name in FEATURE_SETS:
    print(f"--- Feature set: {feature_set_name} ---")
    for (repeat_id, fold_id), group in fold_df.groupby(["repeat_id", "fold_id"]):
        train_idx = group.loc[group["split"] == "train", "row_index"].values
        val_idx = group.loc[group["split"] == "val", "row_index"].values

        train_df = df.loc[train_idx]
        val_df = df.loc[val_idx]
        y_train = train_df[TARGET_COL].values
        y_val = val_df[TARGET_COL].values

        if len(np.unique(y_val)) < 2:
            all_results.append({"feature_set": feature_set_name, "repeat_id": repeat_id,
                                 "fold_id": fold_id, "auc": np.nan,
                                 "note": "val set has only 1 class -- AUC undefined"})
            continue

        X_train, X_val = build_features(feature_set_name, train_df, val_df, train_idx, val_idx)

        model = RandomForestClassifier(**RF_PARAMS)
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_pred_proba)

        all_results.append({"feature_set": feature_set_name, "repeat_id": repeat_id,
                             "fold_id": fold_id, "auc": auc, "note": ""})

results_df = pd.DataFrame(all_results)
results_df.to_csv("auc_per_split_by_featureset_rf.csv", index=False)

summary = (
    results_df.dropna(subset=["auc"])
    .groupby("feature_set")["auc"]
    .agg(mean_auc="mean", std_auc="std", min_auc="min", max_auc="max", n_valid_splits="count")
    .reset_index()
    .sort_values("mean_auc", ascending=False)
)
print("\n=== AUC-ROC summary per feature set (Random Forest, across valid splits) ===")
print(summary.to_string(index=False))
summary.to_csv("auc_summary_by_featureset_rf.csv", index=False)

plt.figure(figsize=(9, 6))
data_to_plot = [results_df[results_df["feature_set"] == fs]["auc"].dropna()
                for fs in FEATURE_SETS]
plt.boxplot(data_to_plot)
plt.xticks(range(1, len(FEATURE_SETS) + 1), FEATURE_SETS)
plt.axhline(y=0.5, color="red", linestyle="--", label="AUC = 0.5 (no skill)")
plt.ylabel("AUC-ROC")
plt.title("AUC-ROC distribution per feature set (Random Forest) across repeated CV splits")
plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()
plt.savefig("auc_comparison_by_featureset_rf.png", dpi=150)
plt.show()

print("\nSaved: auc_per_split_by_featureset_rf.csv, auc_summary_by_featureset_rf.csv, "
      "auc_comparison_by_featureset_rf.png")
