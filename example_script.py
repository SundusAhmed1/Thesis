# train_myeloma_from_csv.py
!pip install scikit-learn
import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ============== CONFIG ==============
CANDIDATE_PATHS = [
    "importcastor20250310full - kopie.csv",     # zonder trailing space
    "importcastor20250310full - kopie.csv ",    # mét trailing space (zoals je snippet)
]
TARGET_COL = "myeloma"
PREDICTION_THRESHOLD = 0.50   # eventueel tunen

# Kolommen volgens jouw schema
TEXT_FIELDS: List[str] = [
    "mmcomment", "diagfree", "cytogen", "treatment_freetext", "mprotein_comment",
]
FLAG_FIELDS: List[str] = [
    "bsymp", "bsymp_fever", "bsymp_nightsweats", "bsymp_weightloss",
    "crab_c", "crab_r", "crab_a", "crab_b",
    "ctkahler", "ctkahler_blesions",
]
OPEN_NUMERIC_FIELDS: List[str] = [
    "diagy",
    "plasmacelperc_bm", "plasmacelperc_per",
    "iftper_report", "iftliq_report",
    "mprotein", "vlk_lam", "vlk_kappa", "vlkratio",
]
ALL_EXPECTED = [TARGET_COL] + TEXT_FIELDS + FLAG_FIELDS + OPEN_NUMERIC_FIELDS

# Tokens voor "niet gedaan"
NOT_DONE_TOKENS = {"-99", "—9", "—99", "–99"}

# ============== HELPERS ==============
def pick_existing_path(candidates):
    for p in candidates:
        if Path(p).exists():
            return p
    # als geen van beide bestaat, probeer zonder/ met ; etc.
    return candidates[0]

def normalize_not_done(s: str) -> str:
    if s is None:
        return ""
    t = str(s).strip()
    return "" if t in NOT_DONE_TOKENS else t

def to_int01_or_nan(x):
    s = normalize_not_done(x)
    if s == "":
        return np.nan
    sl = str(s).lower()
    if sl in {"1", "yes", "ja", "true"}:
        return 1.0
    if sl in {"0", "no", "nee", "false"}:
        return 0.0
    try:
        return float(sl)
    except ValueError:
        return np.nan

def to_float_or_nan(x):
    s = normalize_not_done(x)
    if s == "":
        return np.nan
    s = str(s).replace(",", ".")
    s = re.sub(r"[^\d\.\-eE]", "", s)  # strip > < ~ etc.
    try:
        return float(s)
    except ValueError:
        return np.nan

def ensure_columns(df: pd.DataFrame, cols: List[str]):
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df

# ============== LOAD CSV ==============
csv_path = pick_existing_path(CANDIDATE_PATHS)

# Probeer delimiter automatisch te detecteren (soms ; vanuit Excel/locale)
try:
    df = pd.read_csv(csv_path, sep=None, engine="python")
except Exception:
    # fallback naar komma
    df = pd.read_csv(csv_path)

# Houd alleen kolommen die we nodig hebben (en voeg ontbrekende aan met NaN)
df = ensure_columns(df, ALL_EXPECTED)
df = df[ALL_EXPECTED].copy()

# ============== CLEANING / TYPING ==============
# Target naar int (0/1); onbekend -> 0
df[TARGET_COL] = df[TARGET_COL].apply(to_int01_or_nan).fillna(0).astype(int)

# Flags naar 0/1/NaN (-99 -> NaN)
for c in FLAG_FIELDS:
    df[c] = df[c].apply(to_int01_or_nan)

# Open numeriek naar float (-99 -> NaN)
for c in OPEN_NUMERIC_FIELDS:
    df[c] = df[c].apply(to_float_or_nan)

# Tekstvelden: NOT_DONE_TOKENS -> lege string; anders string
for c in TEXT_FIELDS:
    df[c] = df[c].apply(lambda s: "" if normalize_not_done(s) == "" else str(s))

# ============== FEATURES & SPLIT ==============
X = df[TEXT_FIELDS + FLAG_FIELDS + OPEN_NUMERIC_FIELDS].copy()
y = df[TARGET_COL].astype(int)

print("Target distributie:\n", y.value_counts(dropna=False))

# Als maar 1 klasse aanwezig is, maak minimale tegenvoorbeelden
if y.nunique() == 1:
    print("Alleen één klasse aanwezig — maak minimale tegenvoorbeelden om te kunnen trainen.")
    synth = X.iloc[:max(1, min(5, len(X)))].copy()
    synth_y = 1 - y.iloc[0]
    X = pd.concat([X, synth], ignore_index=True)
    y = pd.concat([y, pd.Series([synth_y] * len(synth))], ignore_index=True)

strat = y if y.nunique() > 1 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=strat
)

# ============== PIPELINE ==============
# Numeriek: impute (median) + scale
num_cols = FLAG_FIELDS + OPEN_NUMERIC_FIELDS
num_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

# Tekst: 1 TF-IDF per kolom (apart gehouden)
def pick_col(colname):
    return FunctionTransformer(lambda Z: Z[colname].fillna("").astype(str), validate=False)

transformers = []
if num_cols:
    transformers.append(("num", num_pipe, num_cols))
for tcol in TEXT_FIELDS:
    transformers.append((
        f"text_{tcol}",
        Pipeline([("pick", pick_col(tcol)),
                  ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1,2)))]),
        [tcol]
    ))

pre = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)

clf = Pipeline([
    ("preprocess", pre),
    ("rf", RandomForestClassifier(random_state=42)),
])

# ============== TRAIN / EVAL ==============
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)[:, 1]
y_pred = (proba >= PREDICTION_THRESHOLD).astype(int)

print(classification_report(y_test, y_pred, zero_division=0))
print("Accuracy:", accuracy_score(y_test, y_pred))
try:
    auc = roc_auc_score(y_test, proba)
    print("ROC AUC:", auc)
except Exception:
    pass

# ============== OPTIONAL: FIGURES (worden opgeslagen) ==============
try:
    import matplotlib.pyplot as plt
    Path("figures").mkdir(exist_ok=True)

    # 1) Verdeling target
    plt.figure()
    y.value_counts().sort_index().plot(kind="bar")
    plt.title("Distributie van myeloma (0/1)")
    plt.xlabel("myeloma")
    plt.ylabel("Aantal")
    plt.tight_layout()
    plt.savefig("figures/target_distribution.png")
    plt.close()

    # 2) Stack bar van flags (0,1,NaN) per veld
    def flag_counts(col):
        return pd.Series(pd.Categorical(df[col], categories=[0.0, 1.0, np.nan])).value_counts(dropna=False)

    flag_df = pd.DataFrame({c: flag_counts(c) for c in FLAG_FIELDS}).T
    flag_df.columns = ["0", "1", "NaN"]
    flag_df.plot(kind="bar", stacked=True, figsize=(10, 6))
    plt.title("Flags (0/1/NaN) per veld")
    plt.xlabel("Veld")
    plt.ylabel("Aantal")
    plt.tight_layout()
    plt.savefig("figures/flags_stacked.png")
    plt.close()

    # 3) Histogrammen voor open numeriek
    for c in OPEN_NUMERIC_FIELDS:
        plt.figure()
        df[c].dropna().plot(kind="hist", bins=30)
        plt.title(f"Histogram {c}")
        plt.xlabel(c)
        plt.ylabel("Frequentie")
        plt.tight_layout()
        plt.savefig(f"figures/hist_{c}.png")
        plt.close()

    # 4) ROC-curve (indien zinvol)
    try:
        from sklearn.metrics import RocCurveDisplay
        plt.figure()
        RocCurveDisplay.from_predictions(y_test, proba)
        plt.title("ROC-curve: myeloma")
        plt.tight_layout()
        plt.savefig("figures/roc_curve.png")
        plt.close()
    except Exception:
        pass

    print("Grafieken opgeslagen in ./figures/")
except Exception as e:
    print(f"Kon geen figuren maken: {e}")
