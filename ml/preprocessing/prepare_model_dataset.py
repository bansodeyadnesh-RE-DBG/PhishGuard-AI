
import pandas as pd
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "ml" / "datasets"

INPUT_PATH = DATASET_DIR / "phishguard_cleaned.csv"
OUTPUT_PATH = DATASET_DIR / "phishguard_model_ready.csv"
EXCLUDED_PATH = DATASET_DIR / "excluded_anomalies.csv"
REPORT_PATH = DATASET_DIR / "model_dataset_report.json"

print("=" * 65)
print("       PHISHGUARD AI - MODEL DATASET PREPARATION")
print("=" * 65)

# Load the verified cleaned dataset
df = pd.read_csv(INPUT_PATH)

original_count = len(df)

# Identify records with failed or invalid feature extraction
anomaly_mask = (
    (df["subdomain_count"] < 0)
    | (df["domain_name_length"] <= 0)
)

# Keep excluded records separately for audit and future review
excluded = df.loc[anomaly_mask].copy()
model_df = df.loc[~anomaly_mask].copy()

# Basic safety checks
if model_df.empty:
    raise ValueError("Model-ready dataset is empty!")

if model_df.isnull().any().any():
    raise ValueError("Missing values found in model-ready dataset!")

if model_df["URL"].duplicated().any():
    raise ValueError("Duplicate URLs found!")

if (model_df["subdomain_count"] < 0).any():
    raise ValueError("Negative subdomain values remain!")

if (model_df["domain_name_length"] <= 0).any():
    raise ValueError("Invalid domain name lengths remain!")

if not model_df["ClassLabel"].isin([0, 1]).all():
    raise ValueError("Invalid class labels found!")

# Save model-ready data and excluded records
model_df.to_csv(OUTPUT_PATH, index=False)
excluded.to_csv(EXCLUDED_PATH, index=False)

# Build a preparation report
class_distribution = (
    model_df["ClassLabel"].value_counts().sort_index().to_dict()
)

report = {
    "original_cleaned_records": int(original_count),
    "excluded_anomaly_records": int(len(excluded)),
    "model_ready_records": int(len(model_df)),
    "excluded_phishing_records": int(
        (excluded["ClassLabel"] == 0).sum()
    ),
    "excluded_legitimate_records": int(
        (excluded["ClassLabel"] == 1).sum()
    ),
    "remaining_phishing_records": int(
        (model_df["ClassLabel"] == 0).sum()
    ),
    "remaining_legitimate_records": int(
        (model_df["ClassLabel"] == 1).sum()
    ),
    "missing_values_remaining": int(
        model_df.isnull().sum().sum()
    ),
    "duplicate_urls_remaining": int(
        model_df["URL"].duplicated().sum()
    ),
    "class_distribution": {
        str(k): int(v)
        for k, v in class_distribution.items()
    }
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\n[1] Preparation results")
print("Original records:", original_count)
print("Excluded records:", len(excluded))
print("Model-ready records:", len(model_df))

print("\n[2] Remaining class distribution")
print("Phishing (0):", int((model_df["ClassLabel"] == 0).sum()))
print("Legitimate (1):", int((model_df["ClassLabel"] == 1).sum()))

print("\n[3] Final verification")
print("Missing values:", model_df.isnull().sum().sum())
print("Duplicate URLs:", model_df["URL"].duplicated().sum())
print("Negative subdomain values:", (model_df["subdomain_count"] < 0).sum())
print("Invalid domain lengths:", (model_df["domain_name_length"] <= 0).sum())

print("\n[4] Files saved")
print("Model-ready dataset:", OUTPUT_PATH)
print("Excluded records:", EXCLUDED_PATH)
print("Preparation report:", REPORT_PATH)

print("\nDataset preparation completed!")
