# ============================================================
# Machine Learning-Based Phishing Website Detection
# model_training.py  —  Training on 30-Feature Kaggle Dataset
#
# Dataset columns use values:  -1 = phishing signal
#                                0 = suspicious / neutral
#                                1 = legitimate signal
# Target column: Result         -1 = phishing,  1 = legitimate
# ============================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')           # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, classification_report
)

# ─────────────────────────────────────────────────────────────
# STEP 1:  Load Dataset
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  Phishing Detection — Model Training")
print("=" * 60)

try:
    df = pd.read_csv('dataset.csv')
    print(f"\n[✓] Loaded dataset  →  {df.shape[0]} rows, {df.shape[1]} columns")
except FileNotFoundError:
    print("\n[!] dataset.csv not found in this folder.")
    print("    Download from Kaggle: akashkr/phishing-website-dataset")
    print("    Rename the file to dataset.csv and re-run.")
    exit(1)

# ─────────────────────────────────────────────────────────────
# STEP 2:  Understand the Dataset Structure
#
# Columns (30 features + index + Result):
#   index                     — row number, DROP it
#   having_IPhaving_IP_Address — -1/1  (IP in URL?)
#   URLURL_Length              — -1/1  (long URL?)
#   Shortining_Service         — -1/1  (URL shortener used?)
#   having_At_Symbol           — -1/1
#   double_slash_redirecting   — -1/1
#   Prefix_Suffix              — -1/1
#   having_Sub_Domain          — -1/0/1
#   SSLfinal_State             — -1/0/1
#   Domain_registeration_length— -1/1
#   Favicon                    — -1/1
#   port                       — -1/1
#   HTTPS_token                — -1/1
#   Request_URL                — -1/0/1
#   URL_of_Anchor              — -1/0/1
#   Links_in_tags              — -1/0/1
#   SFH                        — -1/0/1
#   Submitting_to_email        — -1/1
#   Abnormal_URL               — -1/1
#   Redirect                   — 0/1
#   on_mouseover               — -1/1
#   RightClick                 — -1/1
#   popUpWidnow                — -1/1
#   Iframe                     — -1/1
#   age_of_domain              — -1/1
#   DNSRecord                  — -1/1
#   web_traffic                — -1/0/1
#   Page_Rank                  — -1/1
#   Google_Index               — -1/1
#   Links_pointing_to_page     — -1/0/1
#   Statistical_report         — -1/1
#   Result                     — -1 (phishing) / 1 (legitimate)   ← TARGET
# ─────────────────────────────────────────────────────────────

# Drop the index column — it's just a row number, not a feature
if 'index' in df.columns:
    df = df.drop(columns=['index'])
    print("[✓] Dropped 'index' column (not a feature)")

# All remaining columns except 'Result' are features
FEATURE_COLS = [c for c in df.columns if c != 'Result']
TARGET_COL   = 'Result'

print(f"[✓] Feature columns  : {len(FEATURE_COLS)}")
print(f"[✓] Target column    : {TARGET_COL}")
print(f"\n    Class distribution:")
print(df[TARGET_COL].value_counts().rename({-1: 'Phishing (-1)', 1: 'Legitimate (1)'}).to_string())

# ─────────────────────────────────────────────────────────────
# STEP 3:  Prepare Feature Matrix and Label Vector
# ─────────────────────────────────────────────────────────────

X = df[FEATURE_COLS].values    # shape: (n_samples, 30)
y = df[TARGET_COL].values      # -1 or 1

# Quick sanity check — no missing values expected in this dataset
missing = df[FEATURE_COLS].isnull().sum().sum()
if missing > 0:
    print(f"\n[!] Warning: {missing} missing values found — filling with 0")
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)
    X = df[FEATURE_COLS].values
else:
    print(f"\n[✓] No missing values — dataset is clean")

# ─────────────────────────────────────────────────────────────
# STEP 4:  Train / Test Split  (80 / 20)
# ─────────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size   = 0.20,
    random_state= 42,
    stratify    = y         # keep class ratio equal in both splits
)

print(f"\n[✓] Train / Test split:")
print(f"    Training samples : {len(X_train)}")
print(f"    Testing  samples : {len(X_test)}")

# ─────────────────────────────────────────────────────────────
# STEP 5A:  Train Random Forest
# ─────────────────────────────────────────────────────────────

print("\n[...] Training Random Forest (100 trees)...")

rf_model = RandomForestClassifier(
    n_estimators = 100,
    random_state = 42,
    n_jobs       = -1        # use all CPU cores for speed
)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

print("[✓] Random Forest done.")

# ─────────────────────────────────────────────────────────────
# STEP 5B:  Train SVM
# ─────────────────────────────────────────────────────────────

print("[...] Training SVM (RBF kernel) — may take 30-60 s on large data...")

svm_model = SVC(
    kernel       = 'rbf',
    C            = 1.0,
    random_state = 42
)
svm_model.fit(X_train, y_train)
svm_preds = svm_model.predict(X_test)

print("[✓] SVM done.")

# ─────────────────────────────────────────────────────────────
# STEP 6:  Evaluate Both Models
# ─────────────────────────────────────────────────────────────

def evaluate(name, y_true, y_pred):
    """Print full classification metrics and return a metrics tuple."""
    acc  = accuracy_score (y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1,  zero_division=0)
    rec  = recall_score   (y_true, y_pred, pos_label=1,  zero_division=0)
    f1   = f1_score       (y_true, y_pred, pos_label=1,  zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(f"\n  Classification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=['Phishing', 'Legitimate'],
        zero_division=0
    ))
    print(f"  Confusion Matrix:\n{cm}")
    return acc, prec, rec, f1, cm.tolist()

print("\n" + "=" * 50)
print("  EVALUATION RESULTS")
print("=" * 50)

rf_acc,  rf_prec,  rf_rec,  rf_f1,  rf_cm  = evaluate("Random Forest", y_test, rf_preds)
svm_acc, svm_prec, svm_rec, svm_f1, svm_cm = evaluate("SVM (RBF)",     y_test, svm_preds)

# ─────────────────────────────────────────────────────────────
# STEP 7:  Feature Importance  (Random Forest only)
# ─────────────────────────────────────────────────────────────

print("\n" + "─" * 50)
print("  Random Forest — Feature Importances (top 10)")
print("─" * 50)

importances = pd.Series(
    rf_model.feature_importances_,
    index=FEATURE_COLS
).sort_values(ascending=False)

for i, (feat, imp) in enumerate(importances.items()):
    bar = '█' * int(imp * 80)
    marker = '◄' if i < 3 else ''
    print(f"  {feat:<35} {imp:.4f}  {bar} {marker}")

# ── Save feature importance bar chart ──
fig, ax = plt.subplots(figsize=(9, 7))
importances.plot(kind='barh', ax=ax, color='steelblue', edgecolor='white')
ax.set_title('Random Forest — Feature Importances', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
print("\n[✓] Saved: feature_importance.png")
plt.close()

# ── Save confusion matrix heatmaps ──
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, cm_data, title in zip(
    axes,
    [rf_cm, svm_cm],
    ['Random Forest', 'SVM (RBF)']
):
    sns.heatmap(
        np.array(cm_data), annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=['Phishing', 'Legitimate'],
        yticklabels=['Phishing', 'Legitimate']
    )
    ax.set_title(f'{title}\nConfusion Matrix', fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150)
print("[✓] Saved: confusion_matrices.png")
plt.close()

# ─────────────────────────────────────────────────────────────
# STEP 8:  Select Best Model and Save Bundle
# ─────────────────────────────────────────────────────────────

# Pick winner by F1-Score
if rf_f1 >= svm_f1:
    best_model = rf_model
    best_name  = "Random Forest"
else:
    best_model = svm_model
    best_name  = "SVM"

# Build a complete metrics dict — the Flask app will read this
# to display the performance dashboard without re-running training
metrics_data = {
    "best_model"  : best_name,
    "feature_cols": FEATURE_COLS,         # list of 30 feature names
    "train_size"  : int(len(X_train)),
    "test_size"   : int(len(X_test)),
    "rf": {
        "accuracy" : round(rf_acc  * 100, 2),
        "precision": round(rf_prec * 100, 2),
        "recall"   : round(rf_rec  * 100, 2),
        "f1"       : round(rf_f1   * 100, 2),
        "cm"       : rf_cm,
    },
    "svm": {
        "accuracy" : round(svm_acc  * 100, 2),
        "precision": round(svm_prec * 100, 2),
        "recall"   : round(svm_rec  * 100, 2),
        "f1"       : round(svm_f1   * 100, 2),
        "cm"       : svm_cm,
    },
    "feature_importance": {
        feat: round(float(imp), 5)
        for feat, imp in importances.items()
    },
}

# Save model + metrics together as one pickle bundle
bundle = {
    "model"  : best_model,
    "metrics": metrics_data,
}
with open('model.pkl', 'wb') as f:
    pickle.dump(bundle, f)

print(f"\n{'='*60}")
print(f"  Best Model : {best_name}")
print(f"  F1-Score   : {max(rf_f1, svm_f1)*100:.2f}%")
print(f"  Accuracy   : {(rf_acc if rf_f1>=svm_f1 else svm_acc)*100:.2f}%")
print(f"  Saved      : model.pkl  (model + metrics bundle)")
print(f"{'='*60}")
print("\n[✓] Training complete.  Run:  python app.py\n")
