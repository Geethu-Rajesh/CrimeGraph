
import pandas as pd
from pathlib import Path

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = {
    "Meetings": "meetings_scaled_features.csv",
    "Phone Calls": "phone_calls_scaled_features.csv",
    "Sicilian Mafia": "sicilian_mafia_scaled_features.csv"
}

feature_columns = [
    "Degree_Centrality",
    "Weighted_Degree",
    "Betweenness_Centrality",
    "Closeness_Centrality",
    "Clustering_Coefficient"
]

all_results = []

for dataset_name, filename in datasets.items():

    print("\n" + "=" * 60)
    print(f"HIERARCHICAL CLUSTERING: {dataset_name}")
    print("=" * 60)

    df = pd.read_csv(RESULTS_DIR / filename)
    X = df[feature_columns]

    dataset_scores = []

    for k in range(2, min(11, len(X))):

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

        labels = model.fit_predict(X)

        result = {
            "Dataset": dataset_name,
            "K": k,
            "Silhouette_Score": silhouette_score(X, labels),
            "Davies_Bouldin_Index": davies_bouldin_score(X, labels),
            "Calinski_Harabasz_Score": calinski_harabasz_score(X, labels)
        }

        dataset_scores.append(result)
        all_results.append(result)

    scores_df = pd.DataFrame(dataset_scores)

    print(scores_df.round(4).to_string(index=False))

    best_k = int(
        scores_df.loc[
            scores_df["Silhouette_Score"].idxmax(), "K"
        ]
    )

    print(f"\nBest K based on silhouette score: {best_k}")

    final_model = AgglomerativeClustering(
        n_clusters=best_k,
        linkage="ward"
    )

    final_labels = final_model.fit_predict(X)

    output_df = df[["Node", "Role"]].copy()
    output_df["Hierarchical_Cluster"] = final_labels

    output_file = (
        RESULTS_DIR /
        f"{dataset_name.lower().replace(' ', '_')}_hierarchical_clusters.csv"
    )

    output_df.to_csv(output_file, index=False)

    print(f"Cluster assignments saved: {output_file.name}")

evaluation_df = pd.DataFrame(all_results)

evaluation_df.to_csv(
    RESULTS_DIR / "hierarchical_evaluation_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("HIERARCHICAL CLUSTERING COMPLETED!")
print("=" * 60)
