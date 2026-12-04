import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_PATH = BASE_DIR / "ml" / "datasets" / "train.csv"
REPORT_PATH = BASE_DIR / "ml" / "reports" / "feature_analysis_report.json"

EXCLUDE_COLS = {"URL", "ClassLabel", "registrable_domain"}
CORR_THRESHOLD = 0.90

print("=" * 65)
print("         PHISHGUARD AI - FEATURE ANALYSIS (TRAIN ONLY)")
print("=" * 65)

df = pd.read_csv(TRAIN_PATH)

candidate_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
numeric_cols = df[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()
non_numeric_cols = [c for c in candidate_cols if c not in numeric_cols]

# 1. Constant (zero-variance) features
constant_cols = [c for c in numeric_cols if df[c].nunique(dropna=False) <= 1]
usable_numeric_cols = [c for c in numeric_cols if c not in constant_cols]

# 2. Highly correlated feature pairs (|r| >= 0.90)
corr_matrix = df[usable_numeric_cols].corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

high_corr_pairs = []
for col in upper.columns:
    for row in upper.index:
        val = upper.loc[row, col]
        if pd.notna(val) and val >= CORR_THRESHOLD:
            high_corr_pairs.append({
                "feature_1": row,
                "feature_2": col,
                "abs_correlation": round(float(val), 4)
            })

high_corr_pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)

# 3. Correlation with target (1 = phishing indicator for interpretability)
is_phishing = (df["ClassLabel"] == 0).astype(int)
target_corr = (
    df[usable_numeric_cols]
    .corrwith(is_phishing)
    .dropna()
    .sort_values(key=lambda s: s.abs(), ascending=False)
)

top_target_corr = [
    {"feature": feat, "corr_with_phishing": round(float(val), 4)}
    for feat, val in target_corr.head(15).items()
]

# Save report
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
report = {
    "train_records": int(len(df)),
    "excluded_metadata_cols": sorted(list(EXCLUDE_COLS & set(df.columns))),
    "non_numeric_cols": non_numeric_cols,
    "constant_cols": constant_cols,
    "usable_numeric_feature_count": len(usable_numeric_cols),
    "usable_numeric_features": usable_numeric_cols,
    "high_correlation_threshold": CORR_THRESHOLD,
    "high_correlation_pairs": high_corr_pairs,
    "top_15_target_correlations": top_target_corr
}

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print(f"\nUsable numeric features : {len(usable_numeric_cols)}")
print(f"Non-numeric columns     : {non_numeric_cols}")
print(f"Constant features       : {constant_cols}")
print(f"High-corr pairs (>={CORR_THRESHOLD}): {len(high_corr_pairs)}")

if high_corr_pairs:
    print("\nTop correlated feature pairs:")
    for p in high_corr_pairs[:10]:
        print(f"  {p['feature_1']} <-> {p['feature_2']} : {p['abs_correlation']}")

print("\nTop 10 features correlated with phishing (ClassLabel == 0):")
for item in top_target_corr[:10]:
    print(f"  {item['feature']:30s} : {item['corr_with_phishing']:+.4f}")

print(f"\nReport saved to: {REPORT_PATH}")