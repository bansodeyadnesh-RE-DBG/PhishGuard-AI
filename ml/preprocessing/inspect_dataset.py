
import pandas as pd
from pathlib import Path

# Dataset location
DATASET_PATH = Path("ml/datasets/url_features_extracted1.csv")

print("=" * 60)
print("       PHISHGUARD AI - DATASET INSPECTION")
print("=" * 60)

# Check file
if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH.resolve()}\n"
        "Check the CSV filename and folder location."
    )

print("\n[1] Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")

# Basic information
print("\n[2] Dataset dimensions")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Column names
print("\n[3] Column names")

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")

# First five records
print("\n[4] First five records")

print(df.head().to_string())

# Dataset data types
print("\n[5] Data types")

print(df.dtypes.to_string())

# Missing values
print("\n[6] Missing values")

print(df.isnull().sum().to_string())

print(
    "\nTotal missing values:",
    df.isnull().sum().sum()
)

# Duplicate records
print("\n[7] Duplicate records")

print("Duplicate rows:", df.duplicated().sum())

# Label distribution
print("\n[8] Class distribution")

label_column = "ClassLabel"

if label_column in df.columns:

    print(df[label_column].value_counts(dropna=False))

    print("\nClass percentages:")

    print(
        df[label_column]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
    )

else:
    print("ClassLabel column not found!")

# Statistical summary
print("\n[9] Statistical summary")

print(df.describe(include="all").transpose().to_string())

print("\n" + "=" * 60)
print("           INSPECTION COMPLETED")
print("=" * 60)
