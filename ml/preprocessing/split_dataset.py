
import pandas as pd
import json
import ipaddress

from pathlib import Path
from urllib.parse import urlsplit
from tldextract import TLDExtract
from sklearn.model_selection import StratifiedGroupKFold

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "ml" / "datasets"

INPUT_PATH = DATASET_DIR / "phishguard_model_ready.csv"
TRAIN_PATH = DATASET_DIR / "train.csv"
VALIDATION_PATH = DATASET_DIR / "validation.csv"
TEST_PATH = DATASET_DIR / "test.csv"
REPORT_PATH = DATASET_DIR / "split_report.json"

RANDOM_STATE = 42

# Use the bundled Public Suffix List.
# This avoids downloading it during execution.
extractor = TLDExtract(suffix_list_urls=())


# --------------------------------------------------
# DOMAIN EXTRACTION
# --------------------------------------------------

def get_registrable_domain(url):
    """
    Extract the registrable domain from a URL.

    Examples:
    https://login.example.com/page -> example.com
    https://shop.example.co.uk -> example.co.uk
    """

    url = str(url).strip()

    if not url or url.lower() in {"offline", "nan", "none"}:
        raise ValueError(f"Invalid URL: {url!r}")

    # Add a temporary scheme only for parsing.
    # The original URL is not modified.
    candidate = url if "://" in url else "//" + url

    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname

        if not hostname:
            raise ValueError("Hostname could not be extracted")

        hostname = hostname.lower().rstrip(".")

        # Handle IP addresses separately.
        try:
            ipaddress.ip_address(hostname)
            return f"IP:{hostname}"
        except ValueError:
            pass

        extracted = extractor(hostname)

        if extracted.domain and extracted.suffix:
            return f"DOMAIN:{extracted.domain}.{extracted.suffix}"

        parts = [part for part in hostname.split(".") if part]
        if len(parts) >= 2:
            return f"NON_PSL:{parts[-2]}.{parts[-1]}"
        return f"NON_PSL:{hostname}"

    except Exception as error:
        raise ValueError(
            f"Could not process URL {url!r}: {error}"
        ) from error


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("=" * 65)
print("       PHISHGUARD AI - DOMAIN-AWARE DATASET SPLITTING")
print("=" * 65)

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH)

print("\n[1] Dataset loaded")
print("Total records:", len(df))

if "URL" not in df.columns or "ClassLabel" not in df.columns:
    raise ValueError("Required URL or ClassLabel column is missing")

if df["ClassLabel"].isna().any():
    raise ValueError("Missing class labels detected")

if not df["ClassLabel"].isin([0, 1]).all():
    raise ValueError("Unexpected class labels detected")


# --------------------------------------------------
# EXTRACT DOMAIN GROUPS
# --------------------------------------------------

print("\n[2] Extracting registrable domains...")

domains = []
errors = []

for index, url in enumerate(df["URL"]):
    try:
        domains.append(get_registrable_domain(url))
    except ValueError as error:
        errors.append((index, str(error)))
        domains.append(None)

if errors:
    print("\nDomain extraction errors:", len(errors))

    for error in errors[:10]:
        print(error)

    raise ValueError(
        "Some URLs could not be assigned a domain group. "
        "Review the errors before splitting."
    )

df["registrable_domain"] = domains

print("Domain extraction successful")
print("Unique registrable domains:", df["registrable_domain"].nunique())


# --------------------------------------------------
# FIRST SPLIT: 90% REMAINING, 10% TEST
# --------------------------------------------------

print("\n[3] Creating training/validation and test groups...")

X = df.drop(columns=["ClassLabel"])
y = df["ClassLabel"]
groups = df["registrable_domain"]

test_splitter = StratifiedGroupKFold(
    n_splits=10,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_validation_indices, test_indices = next(
    test_splitter.split(X, y, groups)
)

remaining = df.iloc[train_validation_indices].copy()
test = df.iloc[test_indices].copy()


# --------------------------------------------------
# SECOND SPLIT: APPROXIMATELY 80% TRAIN, 10% VALIDATION
# --------------------------------------------------

print("[4] Separating training and validation groups...")

X_remaining = remaining.drop(columns=["ClassLabel"])
y_remaining = remaining["ClassLabel"]
groups_remaining = remaining["registrable_domain"]

validation_splitter = StratifiedGroupKFold(
    n_splits=9,
    shuffle=True,
    random_state=RANDOM_STATE + 1
)

train_relative_indices, validation_relative_indices = next(
    validation_splitter.split(
        X_remaining,
        y_remaining,
        groups_remaining
    )
)

train = remaining.iloc[train_relative_indices].copy()
validation = remaining.iloc[validation_relative_indices].copy()


# --------------------------------------------------
# LEAKAGE VERIFICATION
# --------------------------------------------------

print("\n[5] Checking domain leakage...")

train_domains = set(train["registrable_domain"])
validation_domains = set(validation["registrable_domain"])
test_domains = set(test["registrable_domain"])

train_validation_overlap = train_domains & validation_domains
train_test_overlap = train_domains & test_domains
validation_test_overlap = validation_domains & test_domains

if train_validation_overlap or train_test_overlap or validation_test_overlap:
    raise ValueError("Domain leakage detected between splits!")

print("Training-validation overlap:", len(train_validation_overlap))
print("Training-test overlap:", len(train_test_overlap))
print("Validation-test overlap:", len(validation_test_overlap))


# --------------------------------------------------
# SAVE SPLITS
# --------------------------------------------------

print("\n[6] Saving datasets...")

train.to_csv(TRAIN_PATH, index=False)
validation.to_csv(VALIDATION_PATH, index=False)
test.to_csv(TEST_PATH, index=False)


# --------------------------------------------------
# REPORT
# --------------------------------------------------

def split_summary(data):
    counts = data["ClassLabel"].value_counts().to_dict()

    return {
        "records": int(len(data)),
        "unique_domains": int(data["registrable_domain"].nunique()),
        "phishing": int(counts.get(0, 0)),
        "legitimate": int(counts.get(1, 0)),
        "phishing_percentage": round(
            float((data["ClassLabel"] == 0).mean() * 100), 2
        ),
        "legitimate_percentage": round(
            float((data["ClassLabel"] == 1).mean() * 100), 2
        )
    }


report = {
    "total_records": int(len(df)),
    "total_unique_domains": int(df["registrable_domain"].nunique()),
    "random_state": RANDOM_STATE,
    "splits": {
        "train": split_summary(train),
        "validation": split_summary(validation),
        "test": split_summary(test)
    },
    "domain_overlap": {
        "train_validation": len(train_validation_overlap),
        "train_test": len(train_test_overlap),
        "validation_test": len(validation_test_overlap)
    }
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 65)
print("                 SPLITTING RESULTS")
print("=" * 65)

for name, data in [
    ("TRAINING", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:
    print(f"\n{name}")
    print("Records:", len(data))
    print("Unique domains:", data["registrable_domain"].nunique())
    print("Phishing:", int((data["ClassLabel"] == 0).sum()))
    print("Legitimate:", int((data["ClassLabel"] == 1).sum()))

print("\nDomain leakage: NONE DETECTED")
print("\nSaved files:")
print(TRAIN_PATH)
print(VALIDATION_PATH)
print(TEST_PATH)
print(REPORT_PATH)

print("\nDataset splitting completed successfully!")
