
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = ["meetings", "phone_calls", "sicilian_mafia"]

for dataset in datasets:

    print("\n" + "=" * 65)
    print(dataset.upper())
    print("=" * 65)

    kmeans = pd.read_csv(
        RESULTS_DIR / f"{dataset}_kmeans_clusters.csv"
    )

    hierarchical = pd.read_csv(
        RESULTS_DIR / f"{dataset}_hierarchical_clusters.csv"
    )

    dbscan = pd.read_csv(
        RESULTS_DIR / f"{dataset}_dbscan_clusters.csv"
    )

    print("\nCLUSTER DISTRIBUTIONS")

    print("\nK-Means:")
    print(kmeans["KMeans_Cluster"].value_counts().sort_index())

    print("\nHierarchical:")
    print(hierarchical["Hierarchical_Cluster"].value_counts().sort_index())

    print("\nDBSCAN:")
    print(dbscan["DBSCAN_Cluster"].value_counts().sort_index())

print("\nFinal model comparison completed!")
