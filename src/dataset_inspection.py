

import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw"

print("=" * 50)
print("SICILIAN MAFIA DATASET INSPECTION")
print("=" * 50)

for file in DATA_PATH.rglob("*.csv"):

    print(f"\nDataset: {file.name}")
    print("-" * 40)

    if file.name.lower() == "meetings.csv":
        df = pd.read_csv(file, sep=r"\s+", header=None)
        df.columns = ["Source", "Target", "Weight"]

    elif file.name.lower() in ["phone_calls.csv", "sicilian mafia.csv"]:
        df = pd.read_csv(file, header=None)
        df.columns = ["Source", "Target", "Weight"]

    elif file.name.lower() == "roles.csv":
        df = pd.read_csv(file)

    else:
        print("Unknown file format. Skipping.")
        continue

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

print("\nInspection completed!")
