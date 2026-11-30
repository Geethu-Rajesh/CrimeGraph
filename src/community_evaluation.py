
import pandas as pd
import networkx as nx
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

datasets = {
    "Meetings": "meetings_cleaned.csv",
    "Phone Calls": "phone_calls_cleaned.csv",
    "Sicilian Mafia": "sicilian_mafia_cleaned.csv"
}


def build_graph(df):
    """Build an undirected graph and combine reciprocal edge weights."""

    G = nx.Graph()

    for _, row in df.iterrows():
        source = str(row["Source"]).strip()
        target = str(row["Target"]).strip()
        weight = float(row["Weight"])

        if source == target:
            continue

        if G.has_edge(source, target):
            G[source][target]["weight"] += weight
        else:
            G.add_edge(source, target, weight=weight)

    return G


def evaluate_louvain(G, weight, resolution=1.0):
    """Run Louvain and calculate structural evaluation metrics."""

    communities = nx.community.louvain_communities(
        G,
        weight=weight,
        resolution=resolution,
        seed=42
    )

    modularity = nx.community.modularity(
        G,
        communities,
        weight=weight,
        resolution=resolution
    )

    sizes = sorted([len(c) for c in communities], reverse=True)

    return {
        "Number_of_Communities": len(communities),
        "Modularity": round(modularity, 4),
        "Largest_Community": max(sizes),
        "Smallest_Community": min(sizes),
        "Community_Sizes": ", ".join(map(str, sizes))
    }


all_results = []

# --------------------------------------------------
# TEST 1: RESOLUTION SENSITIVITY
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEST 1: RESOLUTION SENSITIVITY")
print("=" * 60)

for dataset_name, filename in datasets.items():

    df = pd.read_csv(DATA_DIR / filename)
    G = build_graph(df)

    for resolution in [0.8, 1.0, 1.2]:

        metrics = evaluate_louvain(
            G,
            weight="weight",
            resolution=resolution
        )

        result = {
            "Test": "Resolution Sensitivity",
            "Dataset": dataset_name,
            "Setting": resolution,
            **metrics
        }

        all_results.append(result)

        print(
            f"{dataset_name} | Resolution: {resolution} | "
            f"Communities: {metrics['Number_of_Communities']} | "
            f"Modularity: {metrics['Modularity']}"
        )


# --------------------------------------------------
# TEST 2: WEIGHTED VS UNWEIGHTED
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEST 2: WEIGHTED VS UNWEIGHTED")
print("=" * 60)

for dataset_name, filename in datasets.items():

    df = pd.read_csv(DATA_DIR / filename)
    G = build_graph(df)

    for weight_setting in ["weight", None]:

        label = "Weighted" if weight_setting else "Unweighted"

        metrics = evaluate_louvain(
            G,
            weight=weight_setting,
            resolution=1.0
        )

        result = {
            "Test": "Weighted vs Unweighted",
            "Dataset": dataset_name,
            "Setting": label,
            **metrics
        }

        all_results.append(result)

        print(
            f"{dataset_name} | {label} | "
            f"Communities: {metrics['Number_of_Communities']} | "
            f"Modularity: {metrics['Modularity']}"
        )


# --------------------------------------------------
# TEST 3: PHONE CALL DUPLICATE SENSITIVITY
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEST 3: PHONE CALL DUPLICATE SENSITIVITY")
print("=" * 60)

phone_df = pd.read_csv(DATA_DIR / "phone_calls_cleaned.csv")

# Remove exact duplicate rows for sensitivity comparison
phone_df_without_duplicates = phone_df.drop_duplicates()

phone_variants = {
    "With Duplicates": phone_df,
    "Without Duplicates": phone_df_without_duplicates
}

for variant_name, df in phone_variants.items():

    G = build_graph(df)

    metrics = evaluate_louvain(
        G,
        weight="weight",
        resolution=1.0
    )

    result = {
        "Test": "Phone Call Duplicate Sensitivity",
        "Dataset": "Phone Calls",
        "Setting": variant_name,
        **metrics
    }

    all_results.append(result)

    print(
        f"{variant_name} | "
        f"Communities: {metrics['Number_of_Communities']} | "
        f"Modularity: {metrics['Modularity']}"
    )


# --------------------------------------------------
# SAVE EVALUATION RESULTS
# --------------------------------------------------

evaluation_df = pd.DataFrame(all_results)

evaluation_df.to_csv(
    RESULTS_DIR / "community_evaluation_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("COMMUNITY EVALUATION COMPLETED")
print("=" * 60)

print("Results saved to:")
print(RESULTS_DIR / "community_evaluation_results.csv")
