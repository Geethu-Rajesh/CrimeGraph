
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

summary = []


# ==========================================
# 3. ANALYSE EACH NETWORK
# ==========================================

for name, filename in datasets.items():

    df = pd.read_csv(DATA_PATH / filename)

    print("\n" + "=" * 60)
    print("NETWORK ANALYSIS:", name)
    print("=" * 60)

    # --------------------------------------
    # A. BASIC DATASET INFORMATION
    # --------------------------------------

    nodes = set(df["Source"]) | set(df["Target"])

    print("\nBASIC INFORMATION")
    print("Number of individuals:", len(nodes))
    print("Number of interaction records:", len(df))
    print("Unique directed relationships:",
          df[["Source", "Target"]].drop_duplicates().shape[0])

    # --------------------------------------
    # B. DIRECTED NETWORK
    # --------------------------------------

    directed_df = (
        df.groupby(["Source", "Target"], as_index=False)
        ["Weight"].sum()
    )

    DG = nx.DiGraph()

    DG.add_nodes_from(nodes)

    for _, row in directed_df.iterrows():
        DG.add_edge(
            row["Source"],
            row["Target"],
            weight=row["Weight"]
        )

    print("\nDIRECTED NETWORK")
    print("Directed edges:", DG.number_of_edges())
    print("Network density:", round(nx.density(DG), 4))
    print("Average in-degree:",
          round(sum(dict(DG.in_degree()).values()) / len(nodes), 3))
    print("Average out-degree:",
          round(sum(dict(DG.out_degree()).values()) / len(nodes), 3))

    # --------------------------------------
    # C. UNDIRECTED NETWORK PROJECTION
    # --------------------------------------

    df["Node_A"] = df[["Source", "Target"]].min(axis=1)
    df["Node_B"] = df[["Source", "Target"]].max(axis=1)

    undirected_df = (
        df.groupby(["Node_A", "Node_B"], as_index=False)
        ["Weight"].sum()
    )

    G = nx.Graph()

    G.add_nodes_from(nodes)

    for _, row in undirected_df.iterrows():
        G.add_edge(
            row["Node_A"],
            row["Node_B"],
            weight=row["Weight"]
        )

    print("\nUNDIRECTED NETWORK PROJECTION")
    print("Undirected edges:", G.number_of_edges())
    print("Network density:", round(nx.density(G), 4))

    degrees = dict(G.degree())
    weighted_degrees = dict(G.degree(weight="weight"))

    print("Average degree:", round(
        sum(degrees.values()) / len(nodes), 3
    ))

    print("Average weighted degree:", round(
        sum(weighted_degrees.values()) / len(nodes), 3
    ))

    # --------------------------------------
    # D. CONNECTED COMPONENTS
    # --------------------------------------

    components = list(nx.connected_components(G))

    largest_component = max(
        components,
        key=len
    )

    print("\nCONNECTIVITY")
    print("Connected components:", len(components))
    print("Largest component size:", len(largest_component))
    print("Individuals outside largest component:",
          len(nodes) - len(largest_component))

    # --------------------------------------
    # E. CLUSTERING
    # --------------------------------------

    clustering = nx.average_clustering(G)

    print("\nCLUSTERING")
    print("Average clustering coefficient:",
          round(clustering, 4))

    # --------------------------------------
    # F. WEIGHT ANALYSIS
    # --------------------------------------

    print("\nWEIGHT ANALYSIS")
    print("Minimum weight:", df["Weight"].min())
    print("Maximum weight:", df["Weight"].max())
    print("Average weight:", round(df["Weight"].mean(), 3))

    # --------------------------------------
    # G. SAVE SUMMARY
    # --------------------------------------

    summary.append({
        "Network": name,
        "Nodes": len(nodes),
        "Directed_Edges": DG.number_of_edges(),
        "Undirected_Edges": G.number_of_edges(),
        "Density": nx.density(G),
        "Average_Degree": sum(degrees.values()) / len(nodes),
        "Average_Weighted_Degree":
            sum(weighted_degrees.values()) / len(nodes),
        "Connected_Components": len(components),
        "Largest_Component": len(largest_component),
        "Average_Clustering": clustering,
        "Average_Weight": df["Weight"].mean(),
        "Maximum_Weight": df["Weight"].max()
    })


# ==========================================
# 4. SAVE FINAL EDA SUMMARY
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS_PATH / "network_eda_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL NETWORK COMPARISON")
print("=" * 60)

print(summary_df.to_string(index=False))

print("\nEDA COMPLETED!")
print("Summary saved in:", RESULTS_PATH)
