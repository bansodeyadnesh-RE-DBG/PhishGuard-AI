import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.features.url_extractor import FEATURE_NAMES, extract_features_dataframe

DATASET_DIR = BASE_DIR / "ml" / "datasets"
ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"
REPORTS_DIR = BASE_DIR / "ml" / "reports"

TRAIN_PATH = DATASET_DIR / "train.csv"
VAL_PATH = DATASET_DIR / "validation.csv"
TEST_PATH = DATASET_DIR / "test.csv"

MODEL_PATH = ARTIFACTS_DIR / "phishguard_model.joblib"
META_PATH = ARTIFACTS_DIR / "model_metadata.json"
REPORT_PATH = REPORTS_DIR / "final_evaluation_report.json"

RANDOM_STATE = 42


def get_phishing_probs(model, X: pd.DataFrame) -> np.ndarray:
    phish_idx = list(model.classes_).index(0)
    return model.predict_proba(X)[:, phish_idx]


def evaluate_at_threshold(y_true: pd.Series, phish_probs: np.ndarray, threshold: float) -> dict:
    # Predict 0 (phishing) if prob >= threshold else 1 (legitimate)
    y_pred = np.where(phish_probs >= threshold, 0, 1)
    y_bin = (y_true == 0).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[1, 0]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    auc = round(float(roc_auc_score(y_bin, phish_probs)), 4) if len(np.unique(y_bin)) > 1 else None

    return {
        "records": int(len(y_true)),
        "phishing_count": int((y_true == 0).sum()),
        "legit_count": int((y_true == 1).sum()),
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "roc_auc": auc,
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "confusion_matrix": {
            "true_legitimate_tn": int(tn),
            "false_phishing_fp": int(fp),
            "missed_phishing_fn": int(fn),
            "caught_phishing_tp": int(tp),
        },
    }


def find_best_threshold(y_val: pd.Series, phish_probs: np.ndarray, max_fpr: float = 0.01) -> float:
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.arange(0.20, 0.81, 0.02):
        metrics = evaluate_at_threshold(y_val, phish_probs, thresh)
        if metrics["fpr"] <= max_fpr and metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def main():
    print("=" * 72)
    print("    PHISHGUARD AI - UNIFIED FEATURE TRAINING & FINAL EVALUATION")
    print("=" * 72)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("\n[1] Extracting 28 unified URL features (train / val / test)...")
    t0 = time.perf_counter()
    X_train = extract_features_dataframe(train_df["URL"])
    X_val = extract_features_dataframe(val_df["URL"])
    X_test = extract_features_dataframe(test_df["URL"])
    print(f"    Done in {time.perf_counter() - t0:.2f}s | Shapes: "
          f"train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    y_train = train_df["ClassLabel"]
    y_val = val_df["ClassLabel"]
    y_test = test_df["ClassLabel"]

    # --------------------------------------------------
    # 2. CANDIDATE MODEL TUNING ON VALIDATION SET
    # --------------------------------------------------
    candidates = {
        "RF_depth20": RandomForestClassifier(
            n_estimators=250,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "RF_unconstrained": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGB_default": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_depth=8,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "HistGB_deeper": HistGradientBoostingClassifier(
            max_iter=350,
            learning_rate=0.05,
            max_depth=12,
            min_samples_leaf=20,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    print("\n[2] Training & comparing candidates on validation.csv...")
    print(f"{'Candidate':<20} {'Val F1':>8} {'HTTPS F1':>10} {'Non-IP F1':>10} {'AUC':>8} {'FPR':>8} {'Time':>7}")
    print("-" * 78)

    val_https_mask = val_df["URL"].str.lower().str.startswith("https://")
    val_non_ip_mask = X_val["has_ip_address"] == 0

    trained = {}
    val_results = {}

    for name, model in candidates.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - start, 2)

        probs = get_phishing_probs(model, X_val)
        m_full = evaluate_at_threshold(y_val, probs, 0.50)
        m_https = evaluate_at_threshold(y_val[val_https_mask], probs[val_https_mask], 0.50)
        m_non_ip = evaluate_at_threshold(y_val[val_non_ip_mask], probs[val_non_ip_mask], 0.50)

        trained[name] = model
        val_results[name] = {
            "train_time_sec": elapsed,
            "full_val": m_full,
            "https_only_val": m_https,
            "non_ip_val": m_non_ip,
        }

        print(f"{name:<20} {m_full['f1']:>8.4f} {m_https['f1']:>10.4f} "
              f"{m_non_ip['f1']:>10.4f} {m_full['roc_auc']:>8.4f} "
              f"{m_full['fpr']:>8.4f} {elapsed:>6.1f}s")

    # Select winner by HTTPS-only F1 + Full F1 (rewards real-world generalization)
    best_name = max(
        val_results,
        key=lambda n: (val_results[n]["https_only_val"]["f1"] + val_results[n]["full_val"]["f1"]) / 2,
    )
    best_model = trained[best_name]

    # --------------------------------------------------
    # 3. THRESHOLD CALIBRATION ON VALIDATION SET
    # --------------------------------------------------
    val_probs = get_phishing_probs(best_model, X_val)
    best_threshold = find_best_threshold(y_val, val_probs, max_fpr=0.01)
    print(f"\n[3] Selected model     : {best_name}")
    print(f"    Calibrated thresh  : {best_threshold} (target FPR <= 1.0%)")

    # --------------------------------------------------
    # 4. ONE-TIME FINAL EVALUATION ON TEST SET
    # --------------------------------------------------
    print("\n[4] Final Evaluation on Untouched test.csv")
    test_probs = get_phishing_probs(best_model, X_test)
    test_https_mask = test_df["URL"].str.lower().str.startswith("https://")
    test_non_ip_mask = X_test["has_ip_address"] == 0

    test_eval = {
        "full_test": evaluate_at_threshold(y_test, test_probs, best_threshold),
        "https_only_test": evaluate_at_threshold(
            y_test[test_https_mask], test_probs[test_https_mask], best_threshold
        ),
        "non_ip_test": evaluate_at_threshold(
            y_test[test_non_ip_mask], test_probs[test_non_ip_mask], best_threshold
        ),
    }

    print(f"{'Test Slice':<20} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8} {'FPR':>8} {'Phish/Legit':>14}")
    print("-" * 80)
    for slice_name, m in test_eval.items():
        auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        counts = f"{m['phishing_count']}/{m['legit_count']}"
        print(f"{slice_name:<20} {m['precision']:>8.4f} {m['recall']:>8.4f} "
              f"{m['f1']:>8.4f} {auc_str:>8} {m['fpr']:>8.4f} {counts:>14}")

    # --------------------------------------------------
    # 5. SAVE PRODUCTION ARTIFACTS
    # --------------------------------------------------
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "feature_count": len(FEATURE_NAMES),
        "phishing_probability_threshold": best_threshold,
        "label_mapping": {"0": "phishing", "1": "legitimate"},
        "scheme_feature_excluded": True,
        "test_metrics": test_eval,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    report = {
        "random_state": RANDOM_STATE,
        "selected_model": best_name,
        "calibrated_threshold": best_threshold,
        "validation_comparison": val_results,
        "final_test_evaluation": test_eval,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"\n[5] Saved production artifacts:")
    print(f"    Model    : {MODEL_PATH}")
    print(f"    Metadata : {META_PATH}")
    print(f"    Report   : {REPORT_PATH}")


if __name__ == "__main__":
    main()