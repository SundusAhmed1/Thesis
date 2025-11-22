import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# === SETTINGS ===
INPUT_FILE = "importcastor20250310full - kopie.csv"  # Check filename!
TARGET_COL = "myeloma"
TEXT_FIELDS = ["mmcomment", "diagfree", "cytogen", "treatment_freetext", "mprotein_comment"]

def normalize_not_done(s):
    return "" if str(s).strip() in {"-99", "—9", "—99", "nan", "NaN"} else str(s).strip()

def run():
    print("--- Step 1: Loading and Cleaning Data ---")
    try:
        df = pd.read_csv(INPUT_FILE, sep=None, engine='python')
    except:
        df = pd.read_csv(INPUT_FILE)

    # Clean Target
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors='coerce').fillna(0).astype(int)
    
    # Clean Text & Combine
    for c in TEXT_FIELDS:
        if c not in df.columns: df[c] = ""
        df[c] = df[c].apply(normalize_not_done)
    
    df['combined_text'] = df[TEXT_FIELDS].agg(' '.join, axis=1)

    # Split Train (80%) and Test (20%)
    # We Stratify to keep the same % of myeloma in both sets
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[TARGET_COL]
    )

    print(f"Total rows: {len(df)}")
    print(f"Training rows: {len(train_df)} (Saved to train.csv)")
    print(f"Testing rows:  {len(test_df)} (Saved to test.csv)")

    train_df.to_csv("train.csv", index=False)
    test_df.to_csv("test.csv", index=False)

if __name__ == "__main__":
    run()
   