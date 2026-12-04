import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------
# PATHS & CONSTANTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "ml" / "datasets"
REPORTS_DIR = BASE_DIR / "ml" / "reports"
ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"

TRAIN_PATH = DATASET_DIR / "train.csv"
VAL_PATH = DATASET_DIR / "validation.csv"

COMPARISON_REPORT_PATH = REPORTS_DIR / "model_comparison_val.json"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_baseline_model.joblib"
SCHEMA_PATH = ARTIFACTS_DIR / "feature_schema.json"

RANDOM_STATE = 42
EXCLUDE_COLS = {"URL", "ClassLabel", "registrable_domain"}

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 65)
print("      PHISHGUARD AI - BASELINE MODEL TRAINING & COMPARISON")
print("=" * 65)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

# Select numeric, non-constant features based strictly on train_df
candidate_cols = [c for c in train_df.columns if c not in EXCLUDE_COLS]
numeric_cols = train_df[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()
dropped_constant = [c for c in numeric_cols if train_df[c].nunique(dropna=False) <= 1]
feature_cols = [c for c in numeric_cols if c not in dropped_constant]

X_train = train_df[feature_cols]
y_train = train_df["ClassLabel"]

X_val = val_df[feature_cols]
y_val = val_df["ClassLabel"]

print(f"\nTrain shape      : {X_train.shape}")
print(f"Validation shape : {X_val.shape}")
print(f"Features used    : {len(feature_cols)}")
if dropped_constant:
    print(f"Dropped constant : {dropped_constant}")

# --------------------------------------------------
# DEFINE PIPELINES
# --------------------------------------------------

models = {
    "LogisticRegression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )),
    ]),
    "DecisionTree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        )),
    ]),
    "RandomForest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )),
    ]),
    "GradientBoosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE
        )),
    ]),
}

# --------------------------------------------------
# EVALUATION HELPER (Positive class = 0 = Phishing)
# --------------------------------------------------

def evaluate_model(pipeline, X, y):
    y_pred = pipeline.predict(X)
    classes = list(pipeline.classes_)
    phish_idx = classes.index(0)
    phish_probs = pipeline.predict_proba(X)[:, phish_idx]

    # labels=[1, 0] -> 1 is negative (legitimate), 0 is positive (phishing)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[1, 0]).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    y_true_binary = (y == 0).astype(int)

    return {
        "phishing_precision": round(float(precision_score(y, y_pred, pos_label=0)), 4),
        "phishing_recall": round(float(recall_score(y, y_pred, pos_label=0)), 4),
        "phishing_f1": round(float(f1_score(y, y_pred, pos_label=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_binary, phish_probs)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "false_negative_rate": round(float(fnr), 4),
        "confusion_matrix": {
            "true_legitimate_tn": int(tn),
            "false_phishing_fp": int(fp),
            "missed_phishing_fn": int(fn),
            "caught_phishing_tp": int(tp),
        },
    }

# --------------------------------------------------
# TRAIN & COMPARE
# --------------------------------------------------

results = {}
trained_pipelines = {}

print("\nTraining models...")
for name, pipe in models.items():
    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    elapsed = round(time.perf_counter() - start, 2)

    val_metrics = evaluate_model(pipe, X_val, y_val)
    train_metrics = evaluate_model(pipe, X_train, y_train)

    results[name] = {
        "train_time_sec": elapsed,
        "train_phishing_f1": train_metrics["phishing_f1"],
        "validation": val_metrics,
    }
    trained_pipelines[name] = pipe
    print(f"  [OK] {name:18s} | Val F1: {val_metrics['phishing_f1']:.4f} | "
          f"AUC: {val_metrics['roc_auc']:.4f} | FPR: {val_metrics['false_positive_rate']:.4f} | "
          f"Time: {elapsed}s")

# Pick best model by validation phishing F1
best_name = max(results, key=lambda m: results[m]["validation"]["phishing_f1"])
best_pipeline = trained_pipelines[best_name]

# --------------------------------------------------
# SAVE ARTIFACTS & REPORTS
# --------------------------------------------------

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(best_pipeline, BEST_MODEL_PATH)

schema = {
    "feature_columns": feature_cols,
    "dropped_constant_columns": dropped_constant,
    "label_mapping": {"0": "phishing", "1": "legitimate"},
    "positive_class": 0,
    "selected_best_model": best_name,
}
with open(SCHEMA_PATH, "w", encoding="utf-8") as f:
    json.dump(schema, f, indent=4)

comparison_output = {
    "random_state": RANDOM_STATE,
    "feature_count": len(feature_cols),
    "best_model": best_name,
    "models": results,
}
with open(COMPARISON_REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(comparison_output, f, indent=4)

# --------------------------------------------------
# SUMMARY TABLE
# --------------------------------------------------

print("\n" + "=" * 88)
print(f"{'Model':<20} {'Train F1':>9} {'Val F1':>9} {'Prec':>8} {'Recall':>8} {'ROC-AUC':>9} {'FPR':>8} {'Time':>7}")
print("-" * 88)
for name, data in results.items():
    v = data["validation"]
    print(
        f"{name:<20} {data['train_phishing_f1']:>9.4f} {v['phishing_f1']:>9.4f} "
        f"{v['phishing_precision']:>8.4f} {v['phishing_recall']:>8.4f} "
        f"{v['roc_auc']:>9.4f} {v['false_positive_rate']:>8.4f} {data['train_time_sec']:>6.1f}s"
    )
print("=" * 88)
print(f"\nBest baseline model : {best_name}")
print(f"Model saved to      : {BEST_MODEL_PATH}")
print(f"Schema saved to     : {SCHEMA_PATH}")
print(f"Report saved to     : {COMPARISON_REPORT_PATH}")