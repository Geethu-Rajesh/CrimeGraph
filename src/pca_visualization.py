
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA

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

algorithms = {
    "KMeans_Cluster": "K-Means",
    "Hierarchical_Cluster": "Hierarchical",
    "DBSCAN_Cluster": "DBSCAN"
}

for dataset in datasets:

    df = pd.read_csv(
        RESULTS_DIR / f"{dataset}_scaled_features.csv"
    )

    pca = PCA(n_components=2)
    components = pca.fit_transform(df[features])

    explained = pca.explained_variance_ratio_.sum() * 100

    for column, algorithm in algorithms.items():

        labels_df = pd.read_csv(
            RESULTS_DIR / f"{dataset}_{column.split('_')[0].lower()}_clusters.csv"
        )

        # Match labels to nodes
        merged = df[["Node"]].merge(
            labels_df[["Node", column]],
            on="Node"
        )

        plt.figure(figsize=(8, 6))

        scatter = plt.scatter(
            components[:, 0],
            components[:, 1],
            c=merged[column],
            cmap="tab10",
            s=45
        )

        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.title(f"{dataset.title()} - {algorithm} Clusters")
        plt.colorbar(scatter, label="Cluster")
        plt.figtext(
            0.5, 0.01,
            f"Explained variance: {explained:.2f}%",
            ha="center"
        )
        plt.tight_layout()

        output = RESULTS_DIR / f"{dataset}_{algorithm.lower()}_pca.png"
        plt.savefig(output, dpi=300)
        plt.close()

        print("Saved:", output.name)

print("\nPCA visualisations completed!")
