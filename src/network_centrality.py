
import pandas as pd
import networkx as nx
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_PATH = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_PATH / "data" / "processed"
RESULTS_PATH = BASE_PATH / "results"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. DATASETS
# ==========================================

datasets = {
    "Meetings": "meetings_cleaned.csv",
    "Phone Calls": "phone_calls_cleaned.csv",
    "Sicilian Mafia": "sicilian_mafia_cleaned.csv"
}

roles = pd.read_csv(DATA_PATH / "roles_cleaned.csv")

# ==========================================
# 3. CENTRALITY ANALYSIS
# ==========================================

for name, filename in datasets.items():

    print("\n" + "=" * 60)
    print("CENTRALITY ANALYSIS:", name)
    print("=" * 60)

    df = pd.read_csv(DATA_PATH / filename)

    # Create undirected network projection
    df["Node_A"] = df[["Source", "Target"]].min(axis=1)
    df["Node_B"] = df[["Source", "Target"]].max(axis=1)

    edges = (
        df.groupby(["Node_A", "Node_B"], as_index=False)
        ["Weight"].sum()
    )

    G = nx.Graph()

    G.add_nodes_from(set(df["Source"]) | set(df["Target"]))

    for _, row in edges.iterrows():
        G.add_edge(
            row["Node_A"],
            row["Node_B"],
            weight=row["Weight"]
        )

    # Calculate centrality metrics
    degree = nx.degree_centrality(G)

    betweenness = nx.betweenness_centrality(
        G,
        normalized=True
    )

    closeness = nx.closeness_centrality(G)

    weighted_degree = dict(
        G.degree(weight="weight")
    )

    # Create results table
    centrality_df = pd.DataFrame({
        "Node": list(G.nodes()),
        "Degree_Centrality": [
            degree[node] for node in G.nodes()
        ],
        "Betweenness_Centrality": [
            betweenness[node] for node in G.nodes()
        ],
        "Closeness_Centrality": [
            closeness[node] for node in G.nodes()
        ],
        "Weighted_Degree": [
            weighted_degree[node] for node in G.nodes()
        ]
    })

    # Add available role information
    centrality_df = centrality_df.merge(
        roles[["Node", "Role"]],
        on="Node",
        how="left"
    )

    # Save complete centrality results
    output_file = (
        RESULTS_PATH /
        f"{name.lower().replace(' ', '_')}_centrality.csv"
    )

    centrality_df.to_csv(output_file, index=False)

    # Display top 10 individuals by each metric
    metrics = [
        "Degree_Centrality",
        "Betweenness_Centrality",
        "Closeness_Centrality",
        "Weighted_Degree"
    ]

    for metric in metrics:

        print("\nTop 10 by", metric)

        top_nodes = centrality_df.sort_values(
            by=metric,
            ascending=False
        ).head(10)

        print(
            top_nodes[
                ["Node", "Role", metric]
            ].to_string(index=False)
        )

    print("\nSaved:", output_file)

print("\n" + "=" * 60)
print("CENTRALITY ANALYSIS COMPLETED!")
print("=" * 60)
