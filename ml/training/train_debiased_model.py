import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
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
REPORT_PATH = REPORTS_DIR / "debiased_evaluation_report.json"

RANDOM_STATE = 42
MAX_IP_PHISH_TRAIN = 4000

BENIGN_PATH_TEMPLATES = [
    "/docs/v3/getting-started.html",
    "/en-US/docs/Web/API/Fetch_API",
    "/wiki/Machine_learning",
    "/questions/78234102/python-async-guide",
    "/dp/B09G9HD6PD",
    "/watch?v=dQw4w9WgXcQ",
    "/search?q=python+fastapi&page=2",
    "/articles/2026/12/engineering-overview",
    "/repos/fastapi/fastapi/issues/412",
    "/products/item-4821?ref=nav&lang=en",
    "/3/library/sqlite3.html",
    "/notebooks/intro.ipynb",
    "/mail/u/0/#inbox",
    "/blog/how-to-build-apis-2026",
    "/en-us/windows/wsl/install",
    "/category/technology/page/4/",
    "/user/profile/settings?tab=overview",
    "/releases/tag/v2.14.0",
]

BENIGN_SUBDOMAINS = ["docs", "developer", "en", "learn", "blog", "mail", "api", "app"]


def augment_legitimate_urls(legit_df: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Create realistic deep-path/query/subdomain variants from legitimate homepage URLs
    in train.csv to counter LegitPhish's homepage-only collection bias.
    """
    rng = random.Random(seed)
    augmented_urls = []

    for url in legit_df["URL"]:
        u = str(url).strip().rstrip("/")
        # Only augment bare root URLs (scheme + host only, no existing path)
        after_scheme = u.split("://", 1)[1] if "://" in u else u
        if "/" in after_scheme:
            continue

        # 50% chance to add a realistic deep path/query
        if rng.random() < 0.50:
            path = rng.choice(BENIGN_PATH_TEMPLATES)
            # 30% chance to also add a benign subdomain if none present
            if rng.random() < 0.30 and after_scheme.count(".") == 1:
                scheme = u.split("://", 1)[0] if "://" in u else "https"
                sub = rng.choice(BENIGN_SUBDOMAINS)
                augmented_urls.append(f"{scheme}://{sub}.{after_scheme}{path}")
            else:
                augmented_urls.append(f"{u}{path}")

    return pd.DataFrame({"URL": augmented_urls, "ClassLabel": 1})


def get_phishing_probs(model, X: pd.DataFrame) -> np.ndarray:
    phish_idx = list(model.classes_).index(0)
    return model.predict_proba(X)[:, phish_idx]


def evaluate_at_threshold(y_true: pd.Series, phish_probs: np.ndarray, threshold: float) -> dict:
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
    }


def main():
    print("=" * 72)
    print("       PHISHGUARD AI - DEBIASED TRAINING & EVALUATION PIPELINE")
    print("=" * 72)

    train_df = pd.read_csv(TRAIN_PATH)[["URL", "ClassLabel"]].copy()
    val_df = pd.read_csv(VAL_PATH)[["URL", "ClassLabel"]].copy()
    test_df = pd.read_csv(TEST_PATH)[["URL", "ClassLabel"]].copy()

    # 1. Extract features on raw train to identify IP-based phishing rows
    print("\n[1] Debiasing train.csv (validation.csv & test.csv stay untouched)...")
    X_train_raw = extract_features_dataframe(train_df["URL"])
    is_ip_phish = (train_df["ClassLabel"] == 0) & (X_train_raw["has_ip_address"] == 1)

    ip_phish_df = train_df[is_ip_phish].sample(
        n=min(MAX_IP_PHISH_TRAIN, int(is_ip_phish.sum())),
        random_state=RANDOM_STATE,
    )
    non_ip_phish_df = train_df[(train_df["ClassLabel"] == 0) & (~is_ip_phish)]
    legit_df = train_df[train_df["ClassLabel"] == 1]

    aug_legit_df = augment_legitimate_urls(legit_df, seed=RANDOM_STATE)

    debiased_train_df = pd.concat(
        [ip_phish_df, non_ip_phish_df, legit_df, aug_legit_df],
        ignore_index=True,
    ).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"    Original train rows     : {len(train_df)}")
    print(f"    Capped IP phishing rows : {int(is_ip_phish.sum())} -> {len(ip_phish_df)}")
    print(f"    Non-IP phishing rows    : {len(non_ip_phish_df)}")
    print(f"    Original legit rows     : {len(legit_df)}")
    print(f"    Augmented legit rows    : {len(aug_legit_df)}")
    print(f"    Final debiased train    : {len(debiased_train_df)}")

    # 2. Extract 28 features
    print("\n[2] Extracting 28 features...")
    t0 = time.perf_counter()
    X_train = extract_features_dataframe(debiased_train_df["URL"])
    y_train = debiased_train_df["ClassLabel"]

    X_val = extract_features_dataframe(val_df["URL"])
    y_val = val_df["ClassLabel"]

    X_test = extract_features_dataframe(test_df["URL"])
    y_test = test_df["ClassLabel"]
    print(f"    Done in {time.perf_counter() - t0:.2f}s")

    # 3. Train regularized HistGradientBoosting model
    print("\n[3] Training HistGB_debiased...")
    model = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.05,
        max_depth=10,
        min_samples_leaf=25,
        l2_regularization=3.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    # 4. Calibrate threshold on untouched validation set (FPR <= 1.0%)
    val_probs = get_phishing_probs(model, X_val)
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.arange(0.30, 0.85, 0.02):
        m = evaluate_at_threshold(y_val, val_probs, thresh)
        if m["fpr"] <= 0.01 and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thresh = round(float(thresh), 3)

    print(f"    Calibrated threshold    : {best_thresh}")

    # 5. Evaluate on untouched test.csv
    test_probs = get_phishing_probs(model, X_test)
    test_https_mask = test_df["URL"].str.lower().str.startswith("https://")
    test_non_ip_mask = X_test["has_ip_address"] == 0

    test_eval = {
        "full_test": evaluate_at_threshold(y_test, test_probs, best_thresh),
        "https_only_test": evaluate_at_threshold(
            y_test[test_https_mask], test_probs[test_https_mask], best_thresh
        ),
        "non_ip_test": evaluate_at_threshold(
            y_test[test_non_ip_mask], test_probs[test_non_ip_mask], best_thresh
        ),
    }

    print("\n[4] Untouched test.csv Evaluation")
    print(f"{'Test Slice':<20} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8} {'FPR':>8}")
    print("-" * 66)
    for name, m in test_eval.items():
        auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        print(f"{name:<20} {m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {auc_str:>8} {m['fpr']:>8.4f}")

    # 6. Save artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_name": "HistGB_debiased",
        "feature_names": FEATURE_NAMES,
        "feature_count": len(FEATURE_NAMES),
        "phishing_probability_threshold": best_thresh,
        "label_mapping": {"0": "phishing", "1": "legitimate"},
        "scheme_feature_excluded": True,
        "debiased_training": {
            "capped_ip_phish": MAX_IP_PHISH_TRAIN,
            "augmented_legit_rows": int(len(aug_legit_df)),
        },
        "test_metrics": test_eval,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"\n[5] Saved debiased model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()