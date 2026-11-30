
import pandas as pd
from pathlib import Path
from sklearn.metrics import adjusted_rand_score

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = ["meetings", "phone_calls", "sicilian_mafia"]

for dataset in datasets:

    print("\n" + "=" * 55)
    print(dataset.upper())
    print("=" * 55)

    dbscan = pd.read_csv(
        RESULTS_DIR / f"{dataset}_dbscan_clusters.csv"
    )

    kmeans = pd.read_csv(
        RESULTS_DIR / f"{dataset}_kmeans_clusters.csv"
    )

    hierarchical = pd.read_csv(
        RESULTS_DIR / f"{dataset}_hierarchical_clusters.csv"
    )

    # Match all algorithms using Node IDs
    merged = dbscan[["Node", "DBSCAN_Cluster"]].merge(
        kmeans[["Node", "KMeans_Cluster"]],
        on="Node"
    ).merge(
        hierarchical[["Node", "Hierarchical_Cluster"]],
        on="Node"
    )

    comparisons = {
        "K-Means": "KMeans_Cluster",
        "Hierarchical": "Hierarchical_Cluster"
    }

    for algorithm, column in comparisons.items():

        overall_ari = adjusted_rand_score(
            merged["DBSCAN_Cluster"],
            merged[column]
        )

        # Compare only nodes assigned to DBSCAN clusters
        non_noise = merged["DBSCAN_Cluster"] != -1

        non_noise_ari = adjusted_rand_score(
            merged.loc[non_noise, "DBSCAN_Cluster"],
            merged.loc[non_noise, column]
        )

        print(f"\nDBSCAN vs {algorithm}")
        print("Overall ARI:", round(overall_ari, 4))
        print("Non-noise ARI:", round(non_noise_ari, 4))
        print("Non-noise nodes:", non_noise.sum())

print("\nComparison completed!")
