
import pandas as pd
import networkx as nx
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Networks to analyse separately
datasets = {
    "Meetings": "meetings_cleaned.csv",
    "Phone Calls": "phone_calls_cleaned.csv",
    "Sicilian Mafia": "sicilian_mafia_cleaned.csv"
}


def build_undirected_graph(df):
    """Create a weighted undirected graph."""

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


all_summaries = []

for dataset_name, filename in datasets.items():

    print("\n" + "=" * 55)
    print(f"COMMUNITY DETECTION: {dataset_name}")
    print("=" * 55)

    # Load cleaned dataset
    df = pd.read_csv(DATA_DIR / filename)

    # Build graph
    G = build_undirected_graph(df)

    # Connected components baseline
    components = list(nx.connected_components(G))
    component_sizes = sorted(
        [len(component) for component in components],
        reverse=True
    )

    # Louvain community detection
    communities = nx.community.louvain_communities(
        G,
        weight="weight",
        resolution=1.0,
        seed=42
    )

    # Sort communities by size
    communities = sorted(
        communities,
        key=len,
        reverse=True
    )

    # Calculate modularity
    modularity = nx.community.modularity(
        G,
        communities,
        weight="weight"
    )

    # Assign community IDs to nodes
    assignments = []

    for community_id, community in enumerate(communities, start=1):
        for node in community:
            assignments.append({
                "Node": node,
                "Community_ID": community_id,
                "Community_Size": len(community)
            })

    community_df = pd.DataFrame(assignments)

    # Add role information
    roles_df = pd.read_csv(DATA_DIR / "roles_cleaned.csv")
    community_df = community_df.merge(
        roles_df[["Node", "Role"]],
        on="Node",
        how="left"
    )

    community_df["Role"] = community_df["Role"].fillna("Unknown")

    # Save node-level results
    output_name = dataset_name.lower().replace(" ", "_")
    community_df.to_csv(
        RESULTS_DIR / f"{output_name}_communities.csv",
        index=False
    )

    # Summary
    summary = {
        "Dataset": dataset_name,
        "Nodes": G.number_of_nodes(),
        "Edges": G.number_of_edges(),
        "Connected_Components": len(components),
        "Largest_Component_Size": max(component_sizes),
        "Number_of_Communities": len(communities),
        "Modularity": modularity,
        "Community_Sizes": ", ".join(map(str, [len(c) for c in communities]))
    }

    all_summaries.append(summary)

    print(f"Nodes: {G.number_of_nodes()}")
    print(f"Edges: {G.number_of_edges()}")
    print(f"Connected components: {len(components)}")
    print(f"Component sizes: {component_sizes}")
    print(f"Louvain communities: {len(communities)}")
    print(f"Community sizes: {[len(c) for c in communities]}")
    print(f"Modularity: {modularity:.4f}")

# Save combined summary
summary_df = pd.DataFrame(all_summaries)
summary_df.to_csv(
    RESULTS_DIR / "community_detection_summary.csv",
    index=False
)

print("\nCommunity detection completed successfully!")
print("Results saved in the results folder.")
