
import pandas as pd
from pathlib import Path
from sklearn.cluster import DBSCAN

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = {
    "meetings": {"eps": 1.0, "min_samples": 3},
    "phone_calls": {"eps": 1.2, "min_samples": 3},
    "sicilian_mafia": {"eps": 1.2, "min_samples": 3}
}

feature_columns = [
    "Degree_Centrality",
    "Weighted_Degree",
    "Betweenness_Centrality",
    "Closeness_Centrality",
    "Clustering_Coefficient"
]

for dataset, params in datasets.items():

    df = pd.read_csv(
        RESULTS_DIR / f"{dataset}_scaled_features.csv"
    )

    X = df[feature_columns]

    model = DBSCAN(
        eps=params["eps"],
        min_samples=params["min_samples"]
    )

    df["DBSCAN_Cluster"] = model.fit_predict(X)

    output_path = RESULTS_DIR / f"{dataset}_dbscan_clusters.csv"

    df.to_csv(output_path, index=False)

    print("\n" + "=" * 50)
    print(dataset.upper())
    print("=" * 50)

    print("Parameters:", params)
    print("\nCluster distribution:")
    print(df["DBSCAN_Cluster"].value_counts().sort_index())

    print("\nSaved:", output_path.name)

print("\nAll DBSCAN cluster assignments saved!")
