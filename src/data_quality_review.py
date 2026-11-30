
import pandas as pd
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_PATH / "data" / "processed"

files = {
    "Meetings": "meetings_cleaned.csv",
    "Phone Calls": "phone_calls_cleaned.csv",
    "Sicilian Mafia": "sicilian_mafia_cleaned.csv"
}

for name, filename in files.items():

    df = pd.read_csv(DATA_PATH / filename)

    print("\n" + "=" * 50)
    print("QUALITY REVIEW:", name)
    print("=" * 50)

    # Find repeated directed relationships
    repeated = df[
        df.duplicated(
            subset=["Source", "Target"],
            keep=False
        )
    ]

    print("\nRepeated directed relationships:")
    print(repeated.sort_values(["Source", "Target"]))

    # Find self-loops
    self_loops = df[df["Source"] == df["Target"]]

    print("\nSelf-loops:")
    print(self_loops)

    # Find reverse-direction relationships
    edges = set(zip(df["Source"], df["Target"]))

    reverse_pairs = []

    for source, target in edges:
        if source != target and (target, source) in edges:
            pair = tuple(sorted([source, target]))

            if pair not in reverse_pairs:
                reverse_pairs.append(pair)

    print("\nNumber of reverse-direction pairs:",
          len(reverse_pairs))

    print("Examples:", reverse_pairs[:10])

print("\nQuality review completed!")

print("\n\nDATASET SAMPLE REVIEW")

for name, filename in files.items():

    df = pd.read_csv(DATA_PATH / filename)

    print("\n", name)
    print(df.head(10).to_string(index=False))

print("\n" + "=" * 50)
print("REPEATED RELATIONSHIP WEIGHT ANALYSIS")
print("=" * 50)

for name, filename in files.items():

    df = pd.read_csv(DATA_PATH / filename)

    repeated = (
        df.groupby(["Source", "Target"])
        .agg(
            Number_of_records=("Weight", "count"),
            Weights=("Weight", list),
            Total_weight=("Weight", "sum")
        )
        .reset_index()
    )

    repeated = repeated[
        repeated["Number_of_records"] > 1
    ]

    print(f"\n{name}")
    print(repeated.to_string(index=False))

    exact_duplicates = df[
        df.duplicated(keep=False)
    ]

    print("\nExact duplicate records:")
    print(exact_duplicates.to_string(index=False))
