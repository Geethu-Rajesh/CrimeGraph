

import pandas as pd
from pathlib import Path

# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_PATH = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_PATH / "data" / "raw"
PROCESSED_PATH = BASE_PATH / "data" / "processed"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATASETS
# ==================================================

def load_edge_dataset(filename, separator=","):

    path = RAW_PATH / filename

    df = pd.read_csv(
        path,
        sep=separator,
        header=None,
        names=["Source", "Target", "Weight"]
    )

    return df


meetings = load_edge_dataset("Meetings.csv", separator=r"\s+")
phone_calls = load_edge_dataset("Phone_Calls.csv")
sicilian_mafia = load_edge_dataset("Sicilian Mafia.csv")

roles = pd.read_csv(RAW_PATH / "Roles.csv")


# ==================================================
# 3. BASIC DATA CLEANING
# ==================================================

def clean_edges(df, dataset_name):

    print("\n" + "=" * 50)
    print("CLEANING:", dataset_name)
    print("=" * 50)

    df = df.copy()

    # Remove unnecessary spaces
    df["Source"] = df["Source"].astype("string").str.strip()
    df["Target"] = df["Target"].astype("string").str.strip()

    # Convert weights to numeric
    df["Weight"] = pd.to_numeric(
        df["Weight"], errors="coerce"
    )

    # Identify invalid records
    invalid_rows = df[
        df[["Source", "Target", "Weight"]].isna().any(axis=1)
    ]

    print("Invalid rows:", len(invalid_rows))

    # Remove records with missing values
    df = df.dropna(
        subset=["Source", "Target", "Weight"]
    ).copy()

    # Remove non-positive weights
    invalid_weights = df[df["Weight"] <= 0]

    print("Non-positive weights removed:", len(invalid_weights))

    df = df[df["Weight"] > 0].copy()

    # Report duplicate records
    print("Exact duplicate rows:", df.duplicated().sum())

    # Report repeated directed relationships
    repeated = df[
        df.duplicated(
            subset=["Source", "Target"],
            keep=False
        )
    ]

    print("Rows in repeated relationships:", len(repeated))

    # Report self-loops
    self_loops = df[df["Source"] == df["Target"]]

    print("Self-loops found:", len(self_loops))

    print("Shape after basic cleaning:", df.shape)

    return df


# ==================================================
# 4. CLEAN EACH NETWORK
# ==================================================

meetings_clean = clean_edges(meetings, "Meetings")

calls_clean = clean_edges(phone_calls, "Phone Calls")

sicilian_mafia_clean = clean_edges(
    sicilian_mafia,
    "Sicilian Mafia"
)


# ==================================================
# 5. MEETINGS: REMOVE SELF-LOOPS
#    AND AGGREGATE REPEATED DIRECTED EDGES
# ==================================================

print("\n" + "=" * 50)
print("FINALIZING MEETINGS NETWORK")
print("=" * 50)

before = len(meetings_clean)

# Remove self-interactions
meetings_clean = meetings_clean[
    meetings_clean["Source"] != meetings_clean["Target"]
].copy()

print("Self-loops removed:", before - len(meetings_clean))

# Aggregate repeated directed relationships
meetings_clean = (
    meetings_clean
    .groupby(["Source", "Target"], as_index=False)
    .agg({"Weight": "sum"})
)

print("Meetings after aggregation:", meetings_clean.shape)


# ==================================================
# 6. PHONE CALLS: PRESERVE RECORDS
# ==================================================

print("\n" + "=" * 50)
print("FINALIZING PHONE CALLS NETWORK")
print("=" * 50)

# Preserve all records for now.
# Exact duplicates are flagged for later verification.

phone_duplicates = calls_clean[
    calls_clean.duplicated(keep=False)
].copy()

print("Phone call records preserved:", len(calls_clean))
print("Exact duplicate rows flagged:", len(phone_duplicates))


# ==================================================
# 7. SICILIAN MAFIA NETWORK
# ==================================================

print("\n" + "=" * 50)
print("FINALIZING SICILIAN MAFIA NETWORK")
print("=" * 50)

print("Records preserved:", len(sicilian_mafia_clean))


# ==================================================
# 8. CLEAN ROLE INFORMATION
# ==================================================

print("\n" + "=" * 50)
print("CLEANING ROLES")
print("=" * 50)

roles["Node"] = roles["Node"].astype("string").str.strip()
roles["Role"] = roles["Role"].astype("string").str.strip()

roles["Role"] = roles["Role"].replace("", pd.NA)
roles["Role"] = roles["Role"].fillna("Unknown")


# ==================================================
# 9. ENSURE EVERY INDIVIDUAL HAS A ROLE ENTRY
# ==================================================

all_nodes = set()

for df in [
    meetings_clean,
    calls_clean,
    sicilian_mafia_clean
]:
    all_nodes.update(df["Source"])
    all_nodes.update(df["Target"])

all_nodes.update(roles["Node"])

all_nodes = sorted(all_nodes)

roles_clean = pd.DataFrame({"Node": all_nodes})

roles_clean = roles_clean.merge(
    roles[["Node", "Role"]],
    on="Node",
    how="left"
)

roles_clean["Role"] = roles_clean["Role"].fillna("Unknown")

print("Total individuals:", len(roles_clean))
print(
    "Individuals with unknown roles:",
    (roles_clean["Role"] == "Unknown").sum()
)


# ==================================================
# 10. SAVE PROCESSED DATASETS
# ==================================================

meetings_clean.to_csv(
    PROCESSED_PATH / "meetings_cleaned.csv",
    index=False
)

calls_clean.to_csv(
    PROCESSED_PATH / "phone_calls_cleaned.csv",
    index=False
)

sicilian_mafia_clean.to_csv(
    PROCESSED_PATH / "sicilian_mafia_cleaned.csv",
    index=False
)

roles_clean.to_csv(
    PROCESSED_PATH / "roles_cleaned.csv",
    index=False
)

phone_duplicates.to_csv(
    PROCESSED_PATH / "phone_call_duplicates_review.csv",
    index=False
)


# ==================================================
# 11. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 50)
print("FINAL DATA CLEANING SUMMARY")
print("=" * 50)

print("Meetings:", meetings_clean.shape)
print("Phone Calls:", calls_clean.shape)
print("Sicilian Mafia:", sicilian_mafia_clean.shape)
print("Roles:", roles_clean.shape)

print("\nAll processed files saved in:")
print(PROCESSED_PATH)

print("\nDATA CLEANING COMPLETED!")
