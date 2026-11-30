import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = ["meetings", "phone_calls", "sicilian_mafia"]

features = [
    "Degree_Centrality",
    "Weighted_Degree",
    "Betweenness_Centrality",
    "Closeness_Centrality",
    "Clustering_Coefficient"
]

for dataset in datasets:

    print("\n" + "=" * 50)
    print(dataset.upper())
    print("=" * 50)

    scaled = pd.read_csv(
        RESULTS_DIR / f"{dataset}_scaled_features.csv"
    )

    clusters = pd.read_csv(
        RESULTS_DIR / f"{dataset}_kmeans_clusters.csv"
    )

    merged = scaled.merge(
        clusters[["Node", "KMeans_Cluster"]],
        on="Node"
    )

    cluster_profile = merged.groupby(
        "KMeans_Cluster"
    )[features].mean()

    print(cluster_profile.round(3))