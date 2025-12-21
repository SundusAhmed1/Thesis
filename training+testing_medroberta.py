import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. LOAD DATA
# Training Data (to build the final model)
y_train = np.load("y_train.npy")
X_num_train = np.load("X_num_train.npy")
X_text_train = np.load("X_MedRoBERTa_nl_train.npy")
X_train_final = np.hstack([X_num_train, X_text_train])

# Testing Data (the unseen hold-out set)
y_test = np.load("y_test.npy")
X_num_test = np.load("X_num_test.npy")
X_text_test = np.load("X_MedRoBERTa_nl_test.npy")
X_test_final = np.hstack([X_num_test, X_text_test])

# 2. TRAIN THE FINAL MODEL
print("Training final model on full training set...")
rf_final = RandomForestClassifier(
    n_estimators=100, 
    class_weight='balanced', 
    random_state=42, 
    n_jobs=-1
)
rf_final.fit(X_train_final, y_train)

# 3. TEST THE MODEL
print("Testing on unseen data...")
y_probs = rf_final.predict_proba(X_test_final)[:, 1]
y_preds = rf_final.predict(X_test_final)

# 4. FINAL PERFORMANCE METRICS
final_auc = roc_auc_score(y_test, y_probs)

print("\n" + "="*30)
print("FINAL TEST RESULTS (UNSEEN DATA)")
print("="*30)
print(f"FINAL AUC-ROC: {final_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_preds, target_names=["No Myeloma", "Myeloma"]))

# 5. VISUALIZE CONFUSION MATRIX
cm = confusion_matrix(y_test, y_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Myeloma", "Myeloma"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix: Multiple Myeloma Prediction")
plt.show()
