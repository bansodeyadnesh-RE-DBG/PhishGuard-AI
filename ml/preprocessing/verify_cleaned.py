
import pandas as pd
from pathlib import Path

path = Path("ml/datasets/phishguard_cleaned.csv")

df = pd.read_csv(path)

print("=" * 55)
print("       PHISHGUARD AI - CLEANED DATASET VERIFICATION")
print("=" * 55)

print("\nDataset dimensions:", df.shape)

print("\nMissing values:", df.isnull().sum().sum())

print("Duplicate URLs:", df["URL"].duplicated().sum())

print("\nClass distribution:")
print(df["ClassLabel"].value_counts().sort_index())

print("\nData types:")
print(df.dtypes)

print("\nFirst five records:")
print(df.head().to_string(index=False))

print("\nVerification completed!")
