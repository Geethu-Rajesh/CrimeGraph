
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw"

# Load datasets
meetings = pd.read_csv(
    DATA_PATH / "Meetings.csv",
    sep=r"\s+",
    header=None,
    names=["Source", "Target", "Weight"]
)

calls = pd.read_csv(
    DATA_PATH / "Phone_Calls.csv",
    header=None,
    names=["Source", "Target", "Weight"]
)

combined = pd.read_csv(
    DATA_PATH / "Sicilian Mafia.csv",
    header=None,
    names=["Source", "Target", "Weight"]
)

roles = pd.read_csv(DATA_PATH / "Roles.csv")

datasets = {
    "Meetings": meetings,
    "Phone Calls": calls,
    "Sicilian Mafia": combined
}

# Basic network statistics
for name, df in datasets.items():

    nodes = set(df["Source"]) | set(df["Target"])

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Total interactions:", len(df))
    print("Unique individuals:", len(nodes))
    print("Unique directed relationships:",
          df[["Source", "Target"]].drop_duplicates().shape[0])
    print("Exact duplicate rows:", df.duplicated().sum())

# Compare network overlaps
meeting_edges = set(zip(meetings["Source"], meetings["Target"]))
call_edges = set(zip(calls["Source"], calls["Target"]))
combined_edges = set(zip(combined["Source"], combined["Target"]))

print("\n" + "=" * 45)
print("NETWORK OVERLAP")
print("=" * 45)

print("Meeting and call shared directed edges:",
      len(meeting_edges & call_edges))

print("Meeting edges present in combined dataset:",
      len(meeting_edges & combined_edges))

print("Call edges present in combined dataset:",
      len(call_edges & combined_edges))

# Role statistics
print("\n" + "=" * 45)
print("ROLE INFORMATION")
print("=" * 45)

print("Total individuals in roles file:", len(roles))
print("Known roles:", roles["Role"].notna().sum())
print("Unknown roles:", roles["Role"].isna().sum())
print("Unique role labels:", roles["Role"].nunique())

print("\nRelationship check completed!")
