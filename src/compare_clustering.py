
import pandas as pd
from pathlib import Path
from sklearn.metrics import adjusted_rand_score

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = ["meetings", "phone_calls", "sicilian_mafia"]

print("\n" + "=" * 55)
print("K-MEANS VS HIERARCHICAL CLUSTERING")
print("=" * 55)

for dataset in datasets:

    kmeans = pd.read_csv(
        RESULTS_DIR / f"{dataset}_kmeans_clusters.csv"
    )

    hierarchical = pd.read_csv(
        RESULTS_DIR / f"{dataset}_hierarchical_clusters.csv"
    )

    merged = kmeans[["Node", "KMeans_Cluster"]].merge(
        hierarchical[["Node", "Hierarchical_Cluster"]],
        on="Node"
    )

    ari = adjusted_rand_score(
        merged["KMeans_Cluster"],
        merged["Hierarchical_Cluster"]
    )

    print(f"\n{dataset.upper()}")
    print("Nodes compared:", len(merged))
    print("Adjusted Rand Index:", round(ari, 4))
