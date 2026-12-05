import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

MAIN_FILE = "HEMAT-LLM_export_20250715.csv"
MORTALITY_FILE = "mortality rate.xlsx"

# Overview file with sex and age: not used as model features, only for the error analysis

SEX_FILE = "llm-hematologie-overview.csv"
ID_COL_SEX = None
SEX_FILE_COLS = None

TEXT_FIELDS = ["mmcomment", "diagfree", "cytogen", "treatment_freetext"]
NUMERIC_FIELDS = ["bsymp", "crab_c", "crab_r", "crab_a", "crab_b",
                   "diagy", "mprotein", "vlkratio", "mprotein_comment",
                   "whoscore", "plasmacelperc_bm", "plasmacelperc_per",
                   "bsymp_fever", "bsymp_nightsweats", "bsymp_weightloss",
                   "ctkahler", "ctkahler_blesions", "vlk_lam", "vlk_kappa",
                   "iftper_report", "iftliq_report"]


ID_COL_MAIN = "pseudo_id"
ID_COL_MORTALITY = "PseudoID"
DIAG_YEAR_COL = "diagy"          

STATUS_COL = "living or deceased"
STATUS_DECEASED_VALUE = "deceased"
DEATH_YEAR_COL = "year deceased"

TEST_SIZE = 0.20
N_FOLDS = 5
N_REPEATS = 10
RANDOM_STATE = 42



def normalize_not_done(s):
    """Blank out known missing/not-done codes in TEXT fields."""
    s = str(s).strip()
    return "" if s in {"-99", "-9", "—9", "—99", "nan", "NaN", "None"} else s


DEFAULT_SENTINELS = {-99, -9}
COLUMN_SPECIFIC_SENTINELS = {
    "mprotein": {-99, -9, -95, -98},   # this column also uses -95/-98 for "not done"
}


def clean_numeric(series, col_name):
    """Convert to numeric and replace "not done" codes (-99, -9, and for M-protein
    also -95 and -98) with NaN, so that they are treated as missing values and not
    used as real values in the median imputation."""
    s = pd.to_numeric(series, errors="coerce")
    sentinels = COLUMN_SPECIFIC_SENTINELS.get(col_name, DEFAULT_SENTINELS)
    return s.replace({v: np.nan for v in sentinels})


def run():
    print("--- Part 1: Prepping the data ---")

    try:
        df = pd.read_csv(MAIN_FILE, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(MAIN_FILE)

    if MORTALITY_FILE.lower().endswith((".xlsx", ".xls")):
        mort_df = pd.read_excel(MORTALITY_FILE)
    else:
        mort_df = pd.read_csv(MORTALITY_FILE, sep=None, engine="python")
    df = df.merge(
        mort_df[[ID_COL_MORTALITY, STATUS_COL, DEATH_YEAR_COL]],
        left_on=ID_COL_MAIN, right_on=ID_COL_MORTALITY, how="left"
    )
    missing = df[STATUS_COL].isna().sum()
    if missing:
        print(f"WARNING: {missing} patients have no matching mortality record -- "
              f"check that ID columns match.")

    # Add sex and age from the overview file (used only for the error analysis, not as model input)
    if SEX_FILE:
        if SEX_FILE.lower().endswith((".xlsx", ".xls")):
            extra = pd.read_excel(SEX_FILE)
        else:
            extra = pd.read_csv(SEX_FILE, sep=None, engine="python")
        extra.columns = [str(c).strip() for c in extra.columns]
        print(f"{SEX_FILE}: columns = {list(extra.columns)}")

        id_col = ID_COL_SEX or next((c for c in extra.columns if "pseudo" in c.lower()), None)
        cols = SEX_FILE_COLS or [c for c in extra.columns if c.lower() in ("sex", "gender", "geslacht", "age", "leeftijd")
                                 or any(k in c.lower() for k in ("sex", "gender", "geslacht", "leeftijd"))
                                 or c.lower().startswith("age")]
        if id_col is None or not cols:
            raise SystemExit("Could not detect the ID / sex / age columns in the overview file. "
                             "Set ID_COL_SEX and SEX_FILE_COLS at the top of the script (see the column list above).")
        print(f"Using ID column '{id_col}' and columns {cols}")

        extra = extra[[id_col] + cols].copy()
        extra["_merge_id"] = extra[id_col].astype(str).str.strip()
        extra = extra.drop(columns=[id_col] if id_col != ID_COL_MAIN else [])
        if extra["_merge_id"].duplicated().any():
            print(f"WARNING: {extra['_merge_id'].duplicated().sum()} duplicate IDs in {SEX_FILE}; keeping the first.")
            extra = extra.drop_duplicates(subset="_merge_id")
        n_before = len(df)
        df["_merge_id"] = df[ID_COL_MAIN].astype(str).str.strip()
        df = df.merge(extra, on="_merge_id", how="left", suffixes=("", "_overview")).drop(columns="_merge_id")
        assert len(df) == n_before, "merge changed the number of patients"
        for c in cols:
            cc = c if c in df.columns else c + "_overview"
            print(f"{cc}: {df[cc].isna().sum()} of {len(df)} patients without a value after merging")

    # Clean the text fields and combine them into one text per patient (combined_text)
    for c in TEXT_FIELDS:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].apply(normalize_not_done)
    df["combined_text"] = df[TEXT_FIELDS].agg(" ".join, axis=1).str.strip()

    # Clean the numeric fields
    # "Not done" codes are replaced by missing values here, once for all patients.
    # Imputation and scaling are done later, within each fold, to avoid data leakage.
    for c in NUMERIC_FIELDS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = clean_numeric(df[c], c)

    # Early-mortality label
    # Event = 1 if the patient died on or before 31 December of the year after the year
    # of diagnosis; all other patients are coded 0.
    # The year columns are first converted to numbers, because stray text or empty cells
    # would otherwise make the comparison below fail.
    df[DIAG_YEAR_COL] = pd.to_numeric(df[DIAG_YEAR_COL], errors="coerce")
    df[DEATH_YEAR_COL] = pd.to_numeric(df[DEATH_YEAR_COL], errors="coerce")

    df["is_deceased"] = (df[STATUS_COL].str.lower() == STATUS_DECEASED_VALUE.lower())
    df["cutoff_year"] = df[DIAG_YEAR_COL] + 1
    df["event_within_window"] = np.where(
        df["is_deceased"],
        (df[DEATH_YEAR_COL] <= df["cutoff_year"]).astype(int),
        0
    )

    n_events = df["event_within_window"].sum()
    print(f"Total patients: {len(df)}")
    print(f"Deceased: {df['is_deceased'].sum()}")
    print(f"Events within Y+1 window: {n_events}")
    if n_events < N_FOLDS:
        print(f"WARNING: only {n_events} events for {N_FOLDS}-fold CV -- some folds "
              f"may end up with very few events.")

    # Hold-out test set: stratified 80/20 split
    y = df["event_within_window"].values
    all_rows = np.arange(len(df))
    dev_rows, test_rows = train_test_split(all_rows, test_size=TEST_SIZE,
                                           stratify=y, random_state=RANDOM_STATE)
    dev_rows, test_rows = np.sort(dev_rows), np.sort(test_rows)
    df["set"] = "development"
    df.loc[test_rows, "set"] = "test"
    print(f"\nDevelopment set: {len(dev_rows)} patients, {int(y[dev_rows].sum())} events")
    print(f"Test set:        {len(test_rows)} patients, {int(y[test_rows].sum())} events")
    if y[dev_rows].sum() < N_FOLDS:
        print(f"WARNING: only {int(y[dev_rows].sum())} events in the development set for "
              f"{N_FOLDS}-fold CV.")

    # Repeated stratified CV folds: ONLY on the development set
    # row_index always refers to the row position in data_with_mortality_label.csv

    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS,
                                    random_state=RANDOM_STATE)
    fold_assignments = []
    for split_num, (tr, va) in enumerate(rskf.split(dev_rows, y[dev_rows])):
        repeat_id = split_num // N_FOLDS
        fold_id = split_num % N_FOLDS
        for idx in dev_rows[va]:
            fold_assignments.append({"row_index": idx, "repeat_id": repeat_id,
                                      "fold_id": fold_id, "split": "val"})
        for idx in dev_rows[tr]:
            fold_assignments.append({"row_index": idx, "repeat_id": repeat_id,
                                      "fold_id": fold_id, "split": "train"})
    fold_df = pd.DataFrame(fold_assignments)
    assert not set(fold_df["row_index"]) & set(test_rows), "test patients leaked into the CV folds"

    df.to_csv("data_with_mortality_label.csv", index=False)
    fold_df.to_csv("repeated_cv_fold_assignments.csv", index=False)
    df[["set"]].rename_axis("row_index").reset_index().to_csv("train_test_assignment.csv", index=False)
    print("\nSaved: data_with_mortality_label.csv")
    print("Saved: repeated_cv_fold_assignments.csv (development set only)")
    print("Saved: train_test_assignment.csv")


if __name__ == "__main__":
    run()
