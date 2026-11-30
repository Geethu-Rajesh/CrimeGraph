
import pandas as pd
from pathlib import Path

# Project paths
BASE_PATH = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_PATH / "data" / "processed"

# Files to validate
files = {
    "Meetings": "meetings_cleaned.csv",
    "Phone Calls": "phone_calls_cleaned.csv",
    "Sicilian Mafia": "sicilian_mafia_cleaned.csv"
}

print("=" * 55)
print("FINAL DATA VALIDATION")
print("=" * 55)

for name, filename in files.items():

    df = pd.read_csv(DATA_PATH / filename)

    print(f"\n{name}")
    print("-" * 40)

    # 1. Check columns
    print("Columns:", list(df.columns))

    # 2. Check dimensions
    print("Rows:", len(df))

    # 3. Check missing values
    print("Missing values:", df.isna().sum().sum())

    # 4. Check duplicate records
    print("Exact duplicate rows:", df.duplicated().sum())

    # 5. Check self-loops
    print("Self-loops:", (df["Source"] == df["Target"]).sum())

    # 6. Check invalid weights
    print("Non-positive weights:", (df["Weight"] <= 0).sum())

    # 7. Check unique individuals
    nodes = set(df["Source"]) | set(df["Target"])
    print("Unique individuals:", len(nodes))

    # 8. Check repeated directed relationships
    print(
        "Repeated directed relationships:",
        df.duplicated(
            subset=["Source", "Target"]
        ).sum()
    )

    # 9. Weight statistics
    print("\nWeight statistics:")
    print(df["Weight"].describe())

# Validate roles
print("\n" + "=" * 55)
print("ROLE DATA VALIDATION")
print("=" * 55)

roles = pd.read_csv(DATA_PATH / "roles_cleaned.csv")

print("Total individuals:", len(roles))
print("Missing values:", roles.isna().sum().sum())
print("Duplicate node IDs:", roles["Node"].duplicated().sum())
print("Unknown roles:", (roles["Role"] == "Unknown").sum())

# Validate flagged phone-call duplicates
duplicates = pd.read_csv(
    DATA_PATH / "phone_call_duplicates_review.csv"
)

print("\nFlagged phone-call duplicate records:", len(duplicates))

print("\n" + "=" * 55)
print("VALIDATION COMPLETED")
print("=" * 55)
