
import pandas as pd
import networkx as nx

from pathlib import Path
from sklearn.metrics import adjusted_rand_score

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
    """Create an undirected weighted graph."""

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


def get_assignments(G, weight, resolution=1.0):
    """Run Louvain and return node-to-community assignments."""

    communities = nx.community.louvain_communities(
        G,
        weight=weight,
        resolution=resolution,
        seed=42
    )

    assignments = {}

    for community_id, community in enumerate(communities):
        for node in community:
            assignments[node] = community_id

    return assignments


def compare_partitions(first, second, description):
    """Calculate ARI for two community partitions."""

    # Compare only nodes present in both partitions
    common_nodes = sorted(set(first) & set(second))

    labels_first = [first[node] for node in common_nodes]
    labels_second = [second[node] for node in common_nodes]

    ari = adjusted_rand_score(labels_first, labels_second)

    print(f"{description}: ARI = {ari:.4f}")

    return {
        "Comparison": description,
        "Common_Nodes": len(common_nodes),
        "ARI": round(ari, 4)
    }


all_results = []

# --------------------------------------------------
# TEST 1: RESOLUTION STABILITY
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEST 1: RESOLUTION STABILITY")
print("=" * 60)

for dataset_name, filename in datasets.items():

    df = pd.read_csv(DATA_DIR / filename)
    G = build_graph(df)

    partitions = {}

    for resolution in [0.8, 1.0, 1.2]:
        partitions[resolution] = get_assignments(
            G,
            weight="weight",
            resolution=resolution
        )

    comparisons = [
        (0.8, 1.0),
        (1.0, 1.2),
        (0.8, 1.2)
    ]

    for first_resolution, second_resolution in comparisons:

        description = (
            f"{dataset_name}: Resolution "
            f"{first_resolution} vs {second_resolution}"
        )

        result = compare_partitions(
            partitions[first_resolution],
            partitions[second_resolution],
            description
        )

        result["Dataset"] = dataset_name
        result["Test"] = "Resolution Stability"
        all_results.append(result)


# --------------------------------------------------
# TEST 2: WEIGHTED VS UNWEIGHTED
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEST 2: WEIGHTED VS UNWEIGHTED")
print("=" * 60)

for dataset_name, filename in datasets.items():

    df = pd.read_csv(DATA_DIR / filename)
    G = build_graph(df)

    weighted = get_assignments(G, weight="weight")
    unweighted = get_assignments(G, weight=None)

    result = compare_partitions(
        weighted,
        unweighted,
        f"{dataset_name}: Weighted vs Unweighted"
    )

    result["Dataset"] = dataset_name
    result["Test"] = "Weighted vs Unweighted"
    all_results.append(result)


# --------------------------------------------------
# TEST 3: PHONE CALL DUPLICATE STABILITY
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEST 3: PHONE CALL DUPLICATE STABILITY")
print("=" * 60)

phone_df = pd.read_csv(DATA_DIR / "phone_calls_cleaned.csv")

phone_df_without_duplicates = phone_df.drop_duplicates()

G_with = build_graph(phone_df)
G_without = build_graph(phone_df_without_duplicates)

partition_with = get_assignments(G_with, weight="weight")
partition_without = get_assignments(G_without, weight="weight")

result = compare_partitions(
    partition_with,
    partition_without,
    "Phone Calls: With vs Without Duplicates"
)

result["Dataset"] = "Phone Calls"
result["Test"] = "Duplicate Stability"
all_results.append(result)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

stability_df = pd.DataFrame(all_results)

stability_df.to_csv(
    RESULTS_DIR / "community_stability_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("COMMUNITY STABILITY EVALUATION COMPLETED")
print("=" * 60)

print(stability_df.to_string(index=False))

print("\nResults saved to:")
print(RESULTS_DIR / "community_stability_results.csv")
