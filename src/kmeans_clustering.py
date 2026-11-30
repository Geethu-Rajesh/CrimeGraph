
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

# Input datasets
datasets = {
    "Meetings": "meetings_scaled_features.csv",
    "Phone Calls": "phone_calls_scaled_features.csv",
    "Sicilian Mafia": "sicilian_mafia_scaled_features.csv"
}

# Features used for clustering
feature_columns = [
    "Degree_Centrality",
    "Weighted_Degree",
    "Betweenness_Centrality",
    "Closeness_Centrality",
    "Clustering_Coefficient"
]

# Store evaluation results
all_results = []

for dataset_name, filename in datasets.items():

    print("\n" + "=" * 60)
    print(f"K-MEANS CLUSTERING: {dataset_name}")
    print("=" * 60)

    df = pd.read_csv(RESULTS_DIR / filename)
    X = df[feature_columns]

    dataset_scores = []

    # Test different numbers of clusters
    for k in range(2, min(11, len(X))):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20
        )

        labels = model.fit_predict(X)

        silhouette = silhouette_score(X, labels)
        db_index = davies_bouldin_score(X, labels)
        ch_score = calinski_harabasz_score(X, labels)

        result = {
            "Dataset": dataset_name,
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette_Score": silhouette,
            "Davies_Bouldin_Index": db_index,
            "Calinski_Harabasz_Score": ch_score
        }

        dataset_scores.append(result)
        all_results.append(result)

    scores_df = pd.DataFrame(dataset_scores)

    print(scores_df.round(4).to_string(index=False))

    # Select the K with the highest silhouette score
    best_k = int(
        scores_df.loc[
            scores_df["Silhouette_Score"].idxmax(), "K"
        ]
    )

    print(f"\nBest K based on silhouette score: {best_k}")

    # Fit final K-Means model
    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=20
    )

    final_labels = final_model.fit_predict(X)

    # Save node-level cluster assignments
    output_df = df[["Node", "Role"]].copy()
    output_df["KMeans_Cluster"] = final_labels

    output_file = (
        RESULTS_DIR /
        f"{dataset_name.lower().replace(' ', '_')}_kmeans_clusters.csv"
    )

    output_df.to_csv(output_file, index=False)

    print(f"Cluster assignments saved: {output_file.name}")

# Save combined evaluation results
evaluation_df = pd.DataFrame(all_results)

evaluation_df.to_csv(
    RESULTS_DIR / "kmeans_evaluation_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("K-MEANS CLUSTERING COMPLETED!")
print("=" * 60)
