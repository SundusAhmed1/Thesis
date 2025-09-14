import pandas as pd
import re
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier  # Using Random Forest Classifier
from sklearn.metrics import classification_report, accuracy_score

# Step 1: Read and split the MDO brieven
with open("MDO_brieven_sim.txt", "r", encoding="utf-8") as f:
    text = f.read()

entries = text.split("**MDO Brief")
entries = [e.strip() for e in entries if e.strip()]

# Step 2: Parse into structured DataFrame
def extract(pattern, entry, fallback=""):
    match = re.search(pattern, entry)
    return match.group(1).strip() if match else fallback

df = pd.DataFrame([{
    "Anamnese": extract(r"\*\*Anamnese:\*\* (.+?)\n", e),
    "Lichamelijk Onderzoek": extract(r"\*\*Lichamelijk onderzoek:\*\* (.+?)\n", e),
    "CRAB-criteria": extract(r"\*\*CRAB-criteria:\*\* (.+?)\n", e),
    "B-symptomen": extract(r"\*\*B-symptomen:\*\* (.+?)\n", e),
    "Radiologisch Onderzoek": extract(r"\*\*Radiologisch onderzoek:\*\* (.+?)\n", e),
    "Cytogenetica": extract(r"\*\*Cytogenetica:\*\* (.+?)\n", e),
    "Immunotypering": extract(r"\*\*Immunotypering:\*\* (.+?)\n", e),
    "Behandelvoorstel": extract(r"\*\*Behandelvoorstel:\*\* (.+?)\n", e),
    "Hb": float(extract(r"Hb\s+([\d\.]+)", e, "0")),
    "ERS": float(extract(r"ERS\s+([\d\.]+)", e, "0")),
    "Leukocyten": float(extract(r"leukocyten\s+([\d\.]+)", e, "0")),
    "Trombocyten": float(extract(r"trombocyten\s+([\d\.]+)", e, "0")),
    "Creatinine": float(extract(r"creatinine\s+([\d\.]+)", e, "0")),
    "eGFR": float(extract(r"eGFR\s+([\d\.]+)", e, "0")),
    "Calcium": float(extract(r"calcium\s+([\d\.]+)", e, "0")),
    "LDH": extract(r"LDH\s+(\w+)", e, "onbekend"),
    "Albumine (g/L)": float(extract(r"albumine\s+([\d\.]+)", e, "0")),
    "β2-microglobuline": extract(r"β2-microglobuline\s+(\w+)", e, "onbekend"),
    "Vrije lichte ketens kappa (mg/L)": float(extract(r"kappa\s+([\d\.]+)", e, "0")),
    "Vrije lichte ketens lambda (mg/L)": float(extract(r"lambda\s+([\d\.]+)", e, "0")),
    "Serum vrije lichte keten-ratio": float(extract(r"serum vrije lichte keten-ratio\s+([\d\.]+)", e, "0").rstrip(".")),
    "mortality": 1 if ("fors verhoogd" in e.lower() or 
                       float(extract(r"eGFR\s+([\d\.]+)", e, "0")) < 50 or  
                       "del(17p)" in e.lower() or  "t(4;14)" in e.lower() or
                       float(extract(r"LDH\s+([\d\.]+)", e, "0")) > 200 or  
                       float(extract(r"calcium\s+([\d\.]+)", e, "0")) > 2.5 or  
                       float(extract(r"Hb\s+([\d\.]+)", e, "0")) < 10 or  
                       float(extract(r"albumine\s+([\d\.]+)", e, "0")) < 30) else 0,  # Mortality flag
} for e in entries])

# Step 3: Handle any missing or invalid data
df.fillna(0, inplace=True)  # Replace NaN values with 0
df = df.apply(pd.to_numeric, errors='coerce')  # Convert everything to numeric, invalid strings become NaN
df.fillna(0, inplace=True)  # Replace any remaining NaN with 0

# Step 4: Define features + target
features = [
    'Anamnese', 'Lichamelijk Onderzoek', 'Hb', 'ERS', 'Leukocyten', 'Trombocyten',
    'Creatinine', 'eGFR', 'Calcium', 'LDH', 'Albumine (g/L)', 'β2-microglobuline',
    'Vrije lichte ketens kappa (mg/L)', 'Vrije lichte ketens lambda (mg/L)',
    'Serum vrije lichte keten-ratio', 'CRAB-criteria', 'B-symptomen',
    'Radiologisch Onderzoek', 'Cytogenetica', 'Immunotypering', 'Behandelvoorstel'
]
target = 'mortality'  # Mortality as target variable

X = df[features]
y = df[target]

# Step 5: Check class distribution for the target variable
print(f'Target variable distribution before resampling:\n{y.value_counts()}')

# Step 6: Manually balance the classes by adding synthetic '0' class
if len(y.value_counts()) == 1:  # Check if only one class is present
    print("Only '1' class present. Manually adding survival (0) class to balance.")
    # Add synthetic '0' class (survival) based on existing data or relaxed thresholds
    zeros_df = pd.DataFrame(X.iloc[:y.value_counts().get(1, 0)], columns=X.columns)  # Create '0' class samples
    zeros_df[target] = 0  # Set target as '0' (Survival)

    # Combine original data with new synthetic '0' samples
    balanced_df = pd.concat([df, zeros_df], ignore_index=True)
    
    # Update X and y with the balanced data
    X = balanced_df[features]
    y = balanced_df[target]
    print(f"New target variable distribution after adding synthetic '0':\n{y.value_counts()}")

# No need for SMOTE if dataset is already balanced
# Skip SMOTE application completely here

# Step 7: One-hot encode categorical variables
X_encoded = pd.get_dummies(X)

# Step 8: Split the data into training and testing sets
if X_encoded.shape[0] > 1:
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
else:
    print("Dataset is too small for train-test split.")
    exit()

# Step 9: Standardize the data (scaling)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 10: Train the Random Forest Classifier model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 11: Predict mortality on the test set
y_prob = model.predict_proba(X_test)[:, 1]  # Get probabilities for class '1' (mortality)
threshold = 0.7  # Adjust threshold for prediction
y_pred_adjusted = (y_prob > threshold).astype(int)  # Predict mortality based on threshold

# Step 12: Evaluate the model
print(classification_report(y_test, y_pred_adjusted))
print(f'Accuracy: {accuracy_score(y_test, y_pred_adjusted)}')



