
import pandas as pd
import json
from pathlib import Path

# --------------------------------------------------
# PHISHGUARD AI - DATASET CLEANING
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "ml" / "datasets"

INPUT_PATH = DATASET_DIR / "url_features_extracted1.csv"
OUTPUT_PATH = DATASET_DIR / "phishguard_cleaned.csv"
REPORT_PATH = DATASET_DIR / "cleaning_report.json"

print("=" * 65)
print("       PHISHGUARD AI - DATASET CLEANING")
print("=" * 65)

# 1. Load original dataset
print("\n[1] Loading original dataset...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH)

original_rows = len(df)

print("Original records:", original_rows)

# 2. Validate required columns
print("\n[2] Validating dataset structure...")

required_columns = [
    "URL",
    "url_length",
    "has_ip_address",
    "dot_count",
    "https_flag",
    "url_entropy",
    "token_count",
    "subdomain_count",
    "query_param_count",
    "tld_length",
    "path_length",
    "has_hyphen_in_domain",
    "number_of_digits",
    "tld_popularity",
    "suspicious_file_extension",
    "domain_name_length",
    "percentage_numeric_chars",
    "ClassLabel"
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df[required_columns].copy()

# 3. Handle missing labels
print("\n[3] Removing records with missing labels...")

missing_label_count = int(df["ClassLabel"].isna().sum())

df = df.dropna(subset=["ClassLabel"]).copy()

print("Removed:", missing_label_count)

# 4. Validate labels
print("\n[4] Validating class labels...")

df["ClassLabel"] = pd.to_numeric(
    df["ClassLabel"], errors="raise"
)

valid_labels = {0, 1}

if not set(df["ClassLabel"].unique()).issubset(valid_labels):
    raise ValueError("Unexpected class labels found!")

# 5. Clean URL whitespace
print("\n[5] Cleaning URL strings...")

df["URL"] = df["URL"].astype("string").str.strip()

empty_urls = (
    df["URL"].isna() | df["URL"].eq("")
)

empty_url_count = int(empty_urls.sum())

df = df.loc[~empty_urls].copy()

print("Removed empty URLs:", empty_url_count)

# 6. Check conflicting labels before deduplication
print("\n[6] Checking URL label consistency...")

label_counts = df.groupby("URL")["ClassLabel"].nunique()

conflicting_urls = label_counts[label_counts > 1]

if not conflicting_urls.empty:
    raise ValueError(
        f"Found {len(conflicting_urls)} URLs with conflicting labels. "
        "Manual review required."
    )

print("Conflicting URLs: 0")

# 7. Remove duplicate URLs
print("\n[7] Removing duplicate URLs...")

before_deduplication = len(df)

df = df.drop_duplicates(
    subset=["URL"],
    keep="first"
).copy()

removed_duplicates = before_deduplication - len(df)

print("Duplicate URL records removed:", removed_duplicates)

# 8. Convert class labels to integers
print("\n[8] Converting class labels...")

df["ClassLabel"] = df["ClassLabel"].astype("int64")

print("Class labels:", sorted(df["ClassLabel"].unique()))

# 9. Final validation
print("\n[9] Performing final validation...")

if df.isnull().any().any():
    raise ValueError("Unexpected missing values remain!")

if df["URL"].duplicated().any():
    raise ValueError("Duplicate URLs remain!")

if not df["ClassLabel"].isin([0, 1]).all():
    raise ValueError("Invalid class labels remain!")

# 10. Save cleaned dataset
print("\n[10] Saving cleaned dataset...")

df.to_csv(OUTPUT_PATH, index=False)

# 11. Generate cleaning report
class_distribution = (
    df["ClassLabel"]
    .value_counts()
    .sort_index()
    .to_dict()
)

report = {
    "original_rows": int(original_rows),
    "missing_label_rows_removed": missing_label_count,
    "empty_url_rows_removed": empty_url_count,
    "duplicate_urls_removed": int(removed_duplicates),
    "cleaned_rows": int(len(df)),
    "total_columns": int(len(df.columns)),
    "duplicate_urls_remaining": int(df["URL"].duplicated().sum()),
    "missing_values_remaining": int(df.isnull().sum().sum()),
    "class_distribution": {
        str(k): int(v)
        for k, v in class_distribution.items()
    },
    "negative_subdomain_count": int(
        (df["subdomain_count"] < 0).sum()
    ),
    "zero_domain_name_length": int(
        (df["domain_name_length"] == 0).sum()
    )
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# 12. Display results
print("\n" + "=" * 65)
print("              CLEANING COMPLETED")
print("=" * 65)

print("\nOriginal records:", original_rows)
print("Missing labels removed:", missing_label_count)
print("Empty URLs removed:", empty_url_count)
print("Duplicate URLs removed:", removed_duplicates)

print("\nFinal records:", len(df))
print("Final columns:", len(df.columns))

print("\nFinal class distribution:")

print(df["ClassLabel"].value_counts().sort_index())

print("\nRemaining unusual feature values:")
print("Negative subdomain counts:", report["negative_subdomain_count"])
print("Zero domain-name lengths:", report["zero_domain_name_length"])

print("\nSaved files:")
print(OUTPUT_PATH)
print(REPORT_PATH)

print("\n" + "=" * 65)
