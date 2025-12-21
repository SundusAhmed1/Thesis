import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


INPUT_FILE = "importcastor20250310full - kopie.csv"
TARGET_COL = "myeloma"

# 1. Grouping variables by type
TEXT_FIELDS = [
    "mmcomment", "diagfree", "cytogen", 
    "treatment_freetext", "mprotein_comment"
]


NUMERIC_FIELDS = [
    "diagy", "bsymp", "bsymp_fever", "bsymp_nightsweats", "bsymp_weightloss",
    "plasmacelperc_bm", "plasmacelperc_per", "iftper_report", "iftliq_report",
    "crab_c", "crab_r", "crab_a", "crab_b", "ctkahler", "ctkahler_blesions",
    "mprotein", "vlk_lam", "vlk_kappa", "vlkratio"
]

def normalize_not_done_text(s):
    """Converts missing/not-done indicators in text to empty strings."""
    val = str(s).strip().lower()
    if val in {"-99", "—9", "—99", "nan", "none", ""}:
        return ""
    return val

def run():
    print("--- Step 1: Loading and Cleaning Data ---")
    try:
        df = pd.read_csv(INPUT_FILE, sep=None, engine='python')
    except:
        df = pd.read_csv(INPUT_FILE)

    # Clean Target
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors='coerce').fillna(0).astype(int)
    
    # Clean Numeric Fields (Convert -99 and similar to NaN so imputer can handle them later)
    for col in NUMERIC_FIELDS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # Replace -99 or -9 with NaN (actual missing value)
            df[col] = df[col].replace([-99, -9, -99.0, -9.0], np.nan)
        else:
            df[col] = np.nan

    # Clean Text Fields
    for col in TEXT_FIELDS:
        if col in df.columns:
            df[col] = df[col].apply(normalize_not_done_text)
        else:
            df[col] = ""
    
    # Create the combined text feature
    df['combined_text'] = df[TEXT_FIELDS].agg(' '.join, axis=1)

    # Split train (80%) and test (20%) using stratification
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[TARGET_COL]
    )

    print(f"Total rows: {len(df)}")
    print(f"Features included: {len(NUMERIC_FIELDS)} numeric, {len(TEXT_FIELDS)} text.")
    
    # Save the cleaned datasets
    train_df.to_csv("train.csv", index=False)
    test_df.to_csv("test.csv", index=False)
    print("Files 'train.csv' and 'test.csv' updated successfully.")

if __name__ == "__main__":
    run()
    