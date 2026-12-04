
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "ml" / "datasets" / "phishguard_cleaned.csv"

df = pd.read_csv(DATASET_PATH)

# Identify records with suspicious feature values
anomalies = (
    (df["subdomain_count"] < 0)
    | (df["domain_name_length"] <= 0)
)

# Check whether URLs contain an explicit scheme
has_scheme = df["URL"].str.match(
    r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
    na=False
)

print("=" * 65)
print("       PHISHGUARD AI - URL FORMAT INVESTIGATION")
print("=" * 65)

print("\n[1] URL scheme distribution")

print("\nAll records:")
print("With scheme:", int(has_scheme.sum()))
print("Without scheme:", int((~has_scheme).sum()))

print("\nAnomalous records:")
print("With scheme:", int((anomalies & has_scheme).sum()))
print("Without scheme:", int((anomalies & ~has_scheme).sum()))

print("\n[2] Class distribution of records without scheme")
print(
    df.loc[~has_scheme, "ClassLabel"]
    .value_counts()
    .sort_index()
)

print("\n[3] Anomalous records with explicit schemes")

print(
    df.loc[
        anomalies & has_scheme,
        ["URL", "subdomain_count", "domain_name_length", "ClassLabel"]
    ].head(15).to_string(index=False)
)

print("\n[4] Anomalous records without explicit schemes")

print(
    df.loc[
        anomalies & ~has_scheme,
        ["URL", "subdomain_count", "domain_name_length", "ClassLabel"]
    ].head(15).to_string(index=False)
)

print("\n[5] Special invalid URL values")

print(
    df.loc[
        df["URL"].str.strip().str.lower().isin(
            ["offline", "nan", "none", ""]
        ),
        ["URL", "ClassLabel"]
    ].to_string(index=False)
)

print("\nInvestigation completed!")
