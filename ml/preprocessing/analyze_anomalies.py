
import pandas as pd
from pathlib import Path
from urllib.parse import urlsplit

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "ml" / "datasets" / "phishguard_cleaned.csv"
OUTPUT_PATH = BASE_DIR / "ml" / "datasets" / "anomaly_review.csv"

print("=" * 65)
print("       PHISHGUARD AI - ANOMALY INVESTIGATION")
print("=" * 65)

df = pd.read_csv(DATASET_PATH)

# Identify unusual feature values
negative_subdomains = df["subdomain_count"] < 0
zero_domain_length = df["domain_name_length"] <= 0

# Extract hostnames for investigation only.
# This does not modify the original URL column.
def extract_hostname(url):
    try:
        value = str(url).strip()

        if not value or value.lower() in {"offline", "nan", "none"}:
            return None

        if "://" not in value:
            value = "//" + value

        return urlsplit(value).hostname
    except Exception:
        return None

df["investigated_hostname"] = df["URL"].apply(extract_hostname)

missing_hostname = df["investigated_hostname"].isna()

# Combine all anomaly conditions
anomaly_mask = (
    negative_subdomains
    | zero_domain_length
    | missing_hostname
)

anomalies = df.loc[anomaly_mask].copy()

print("\n[1] Overall anomaly counts")
print("Negative subdomain count:", int(negative_subdomains.sum()))
print("Zero/negative domain length:", int(zero_domain_length.sum()))
print("Missing/unparseable hostname:", int(missing_hostname.sum()))
print("Total records flagged:", len(anomalies))

print("\n[2] Overlapping anomalies")
print(
    "Both negative subdomains and invalid domain length:",
    int((negative_subdomains & zero_domain_length).sum())
)

print("\n[3] Anomalies by class label")
print(
    anomalies.groupby("ClassLabel").size().rename(
        index={0: "Phishing", 1: "Legitimate"}
    )
)

print("\n[4] Example anomalous records")
columns = [
    "URL",
    "subdomain_count",
    "domain_name_length",
    "ClassLabel",
    "investigated_hostname"
]

print(anomalies[columns].head(20).to_string(index=False))

# Save all flagged records for manual inspection
anomalies.to_csv(OUTPUT_PATH, index=False)

print("\n[5] Investigation file saved:")
print(OUTPUT_PATH)

print("\nAnomaly investigation completed!")
