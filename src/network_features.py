
import pandas as pd
import networkx as nx
from pathlib import Path

# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

datasets = {
    "Meetings": "meetings_cleaned.csv",
    "Phone Calls": "phone_calls_cleaned.csv",
    "Sicilian Mafia": "sicilian_mafia_cleaned.csv"
}


# --------------------------------------------------
# BUILD UNDIRECTED WEIGHTED GRAPH
# --------------------------------------------------

def build_graph(df):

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


# --------------------------------------------------
# EXTRACT NETWORK FEATURES
# --------------------------------------------------

all_feature_summaries = []

for dataset_name, filename in datasets.items():

    print("\n" + "=" * 60)
    print(f"FEATURE EXTRACTION: {dataset_name}")
    print("=" * 60)

    # Load cleaned dataset
    df = pd.read_csv(DATA_DIR / filename)

    # Construct graph
    G = build_graph(df)

    # Calculate network features
    degree_centrality = nx.degree_centrality(G)

    betweenness = nx.betweenness_centrality(
        G,
        normalized=True
    )

    closeness = nx.closeness_centrality(G)

    clustering = nx.clustering(G)

    weighted_degree = dict(G.degree(weight="weight"))

    # Create feature dataframe
    feature_df = pd.DataFrame({
        "Node": list(G.nodes()),
        "Degree_Centrality": [
            degree_centrality[node] for node in G.nodes()
        ],
        "Weighted_Degree": [
            weighted_degree[node] for node in G.nodes()
        ],
        "Betweenness_Centrality": [
            betweenness[node] for node in G.nodes()
        ],
        "Closeness_Centrality": [
            closeness[node] for node in G.nodes()
        ],
        "Clustering_Coefficient": [
            clustering[node] for node in G.nodes()
        ]
    })

    # Add role metadata for later interpretation only
    roles_df = pd.read_csv(DATA_DIR / "roles_cleaned.csv")

    feature_df = feature_df.merge(
        roles_df[["Node", "Role"]],
        on="Node",
        how="left"
    )

    feature_df["Role"] = feature_df["Role"].fillna("Unknown")

    # Save feature dataset
    output_name = dataset_name.lower().replace(" ", "_")

    feature_df.to_csv(
        RESULTS_DIR / f"{output_name}_features.csv",
        index=False
    )

    # Display summary
    print(f"Nodes: {G.number_of_nodes()}")
    print(f"Features extracted: 5")
    print(f"Feature dataset shape: {feature_df.shape}")

    print("\nFeature statistics:")
    print(
        feature_df.drop(columns=["Node", "Role"]).describe().round(4)
    )

    all_feature_summaries.append({
        "Dataset": dataset_name,
        "Nodes": G.number_of_nodes(),
        "Number_of_Features": 5
    })


# --------------------------------------------------
# SAVE EXTRACTION SUMMARY
# --------------------------------------------------

summary_df = pd.DataFrame(all_feature_summaries)

summary_df.to_csv(
    RESULTS_DIR / "feature_extraction_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 60)

print("All feature datasets saved in the results folder.")
