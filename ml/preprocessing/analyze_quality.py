
import pandas as pd
from pathlib import Path

DATASET_PATH = Path("ml/datasets/url_features_extracted1.csv")

df = pd.read_csv(DATASET_PATH)

print("=" * 65)
print("       PHISHGUARD AI - DATA QUALITY ANALYSIS")
print("=" * 65)

# 1. Exact duplicate rows
print("\n[1] Exact duplicate rows")

print("Duplicate rows:", df.duplicated().sum())

# 2. Duplicate URLs
print("\n[2] Duplicate URL analysis")

duplicate_urls = df[df.duplicated(subset=["URL"], keep=False)]

print("Rows belonging to repeated URLs:", len(duplicate_urls))
print("Number of distinct repeated URLs:", duplicate_urls["URL"].nunique())

# 3. Conflicting labels
print("\n[3] Conflicting URL labels")

valid_labels = df.dropna(subset=["ClassLabel"])

label_counts = valid_labels.groupby("URL")["ClassLabel"].nunique()

conflicting_urls = label_counts[label_counts > 1]

print("URLs with conflicting labels:", len(conflicting_urls))

if len(conflicting_urls) > 0:
    print(
        df[df["URL"].isin(conflicting_urls.index)]
        [["URL", "ClassLabel"]]
        .head(20)
        .to_string(index=False)
    )

# 4. Missing values
print("\n[4] Missing value records")

missing_rows = df[df.isnull().any(axis=1)]

print(missing_rows.to_string(index=False))

# 5. Suspicious feature values
print("\n[5] Unusual feature values")

checks = {
    "subdomain_count": lambda s: s < 0,
    "domain_name_length": lambda s: s <= 0,
    "url_length": lambda s: s <= 0,
    "tld_length": lambda s: s < 0,
    "path_length": lambda s: s < 0,
    "number_of_digits": lambda s: s < 0,
    "percentage_numeric_chars": lambda s: (s < 0) | (s > 100),
    "url_entropy": lambda s: s < 0,
}

for column, condition in checks.items():
    mask = condition(df[column].dropna())
    print(f"{column}: {mask.sum()} unusual records")

# Show subdomain count anomalies
print("\n[6] Negative subdomain count examples")

print(
    df[df["subdomain_count"] < 0]
    [["URL", "subdomain_count", "domain_name_length", "ClassLabel"]]
    .head(15)
    .to_string(index=False)
)

# Show zero domain length examples
print("\n[7] Zero domain length examples")

print(
    df[df["domain_name_length"] == 0]
    [["URL", "domain_name_length", "ClassLabel"]]
    .head(15)
    .to_string(index=False)
)

# 8. URL duplicate groups with differing features
print("\n[8] Repeated URLs with differing feature values")

feature_columns = [
    col for col in df.columns
    if col != "URL"
]

feature_variation = (
    duplicate_urls.groupby("URL")[feature_columns]
    .nunique()
)

varying_urls = feature_variation[
    feature_variation.gt(1).any(axis=1)
]

print("Repeated URLs with differing features:", len(varying_urls))

if len(varying_urls) > 0:
    print(
        df[df["URL"].isin(varying_urls.index)]
        [["URL", "ClassLabel"]]
        .head(20)
        .to_string(index=False)
    )

# 9. Label validation
print("\n[9] Label validation")

print("Unique labels:", sorted(df["ClassLabel"].dropna().unique()))

print("\n" + "=" * 65)
print("             QUALITY ANALYSIS COMPLETED")
print("=" * 65)
