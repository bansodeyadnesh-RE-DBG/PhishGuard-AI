import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "ml" / "datasets"
ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"
REPORTS_DIR = BASE_DIR / "ml" / "reports"

TRAIN_PATH = DATASET_DIR / "train.csv"
VAL_PATH = DATASET_DIR / "validation.csv"
MODEL_PATH = ARTIFACTS_DIR / "best_baseline_model.joblib"
SCHEMA_PATH = ARTIFACTS_DIR / "feature_schema.json"
AUDIT_REPORT_PATH = REPORTS_DIR / "bias_and_ablation_report.json"

RANDOM_STATE = 42

print("=" * 72)
print("      PHISHGUARD AI - BIAS, ABLATION & FEATURE SCHEMA AUDIT")
print("=" * 72)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
best_model = joblib.load(MODEL_PATH)

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

feature_cols = schema["feature_columns"]

# --------------------------------------------------
# 1. FULL FEATURE SCHEMA & VALUE PROFILES (TRAIN)
# --------------------------------------------------
print("\n[1] All 16 Features (Train min / median / max / nunique)")
print(f"{'Feature':<30} {'Min':>8} {'Med':>8} {'Max':>10} {'Unique':>8}")
print("-" * 70)
feature_profiles = {}
for col in feature_cols:
    s = train_df[col]
    profile = {
        "min": round(float(s.min()), 4),
        "median": round(float(s.median()), 4),
        "max": round(float(s.max()), 4),
        "nunique": int(s.nunique()),
    }
    feature_profiles[col] = profile
    print(f"{col:<30} {profile['min']:>8.2f} {profile['median']:>8.2f} {profile['max']:>10.2f} {profile['nunique']:>8}")

# --------------------------------------------------
# 2. RANDOM FOREST FEATURE IMPORTANCES
# --------------------------------------------------
rf_clf = best_model.named_steps["clf"]
importances = sorted(
    zip(feature_cols, rf_clf.feature_importances_),
    key=lambda x: x[1],
    reverse=True,
)

print("\n[2] Random Forest Feature Importances")
for feat, imp in importances:
    bar = "#" * int(imp * 40)
    print(f"  {feat:<30} {imp:.4f}  {bar}")

# --------------------------------------------------
# 3. SHORTCUT BIAS CHECK (https_flag & has_ip_address)
# --------------------------------------------------
print("\n[3] Class Breakdown for Suspected Shortcut Features (Train)")
for col in ["https_flag", "has_ip_address", "tld_popularity"]:
    if col in train_df.columns:
        print(f"\n  Crosstab: {col} vs ClassLabel (0=Phishing, 1=Legit)")
        ct = pd.crosstab(train_df[col], train_df["ClassLabel"])
        print(ct.to_string())

# --------------------------------------------------
# 4. ABLATION TEST: WITH vs WITHOUT https_flag
# --------------------------------------------------
def eval_phishing(pipe, X, y):
    y_pred = pipe.predict(X)
    phish_idx = list(pipe.classes_).index(0)
    phish_prob = pipe.predict_proba(X)[:, phish_idx]
    y_bin = (y == 0).astype(int)

    # Handle slices where only one class might exist
    auc = round(float(roc_auc_score(y_bin, phish_prob)), 4) if len(np.unique(y_bin)) > 1 else None
    return {
        "records": int(len(y)),
        "phishing_count": int((y == 0).sum()),
        "legit_count": int((y == 1).sum()),
        "precision": round(float(precision_score(y, y_pred, pos_label=0, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, pos_label=0, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, pos_label=0, zero_division=0)), 4),
        "roc_auc": auc,
    }

no_https_cols = [c for c in feature_cols if c != "https_flag"]

rf_no_https = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )),
])
rf_no_https.fit(train_df[no_https_cols], train_df["ClassLabel"])

https_val_mask = val_df["https_flag"] == 1

ablation_results = {
    "all_features_on_full_val": eval_phishing(
        best_model, val_df[feature_cols], val_df["ClassLabel"]
    ),
    "no_https_flag_on_full_val": eval_phishing(
        rf_no_https, val_df[no_https_cols], val_df["ClassLabel"]
    ),
    "all_features_on_https_only_val": eval_phishing(
        best_model,
        val_df.loc[https_val_mask, feature_cols],
        val_df.loc[https_val_mask, "ClassLabel"],
    ),
    "no_https_flag_on_https_only_val": eval_phishing(
        rf_no_https,
        val_df.loc[https_val_mask, no_https_cols],
        val_df.loc[https_val_mask, "ClassLabel"],
    ),
}

print("\n[4] Ablation Test on Validation Set")
print(f"{'Experiment':<34} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8} {'Phish/Legit':>14}")
print("-" * 84)
for name, m in ablation_results.items():
    auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
    counts = f"{m['phishing_count']}/{m['legit_count']}"
    print(f"{name:<34} {m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {auc_str:>8} {counts:>14}")

# --------------------------------------------------
# 5. SAMPLE ROWS FOR EXTRACTOR REVERSE-ENGINEERING
# --------------------------------------------------
print("\n[5] Sample URLs + Features (3 Phishing, 3 Legitimate)")
sample_df = pd.concat([
    train_df[train_df["ClassLabel"] == 0].head(3),
    train_df[train_df["ClassLabel"] == 1].head(3),
])
for idx, row in sample_df.iterrows():
    label_str = "PHISHING" if row["ClassLabel"] == 0 else "LEGIT"
    print(f"\n  [{label_str}] {row['URL']}")
    vals = {c: row[c] for c in feature_cols}
    print(f"  {vals}")

# Save report
report = {
    "feature_profiles": feature_profiles,
    "rf_feature_importances": [
        {"feature": f, "importance": round(float(i), 6)} for f, i in importances
    ],
    "ablation_results": ablation_results,
}
with open(AUDIT_REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print(f"\nAudit report saved to: {AUDIT_REPORT_PATH}")