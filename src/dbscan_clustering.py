
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = ["meetings", "phone_calls", "sicilian_mafia"]

eps_values = [0.5, 0.7, 1.0, 1.2, 1.5, 2.0]
min_samples_values = [3, 5]

all_results = []

for dataset in datasets:

    print("\n" + "=" * 55)
    print(f"DBSCAN CLUSTERING: {dataset.upper()}")
    print("=" * 55)

    df = pd.read_csv(
        RESULTS_DIR / f"{dataset}_scaled_features.csv"
    )

    feature_columns = [
        "Degree_Centrality",
        "Weighted_Degree",
        "Betweenness_Centrality",
        "Closeness_Centrality",
        "Clustering_Coefficient"
    ]

    X = df[feature_columns]

    for eps in eps_values:
        for min_samples in min_samples_values:

            model = DBSCAN(
                eps=eps,
                min_samples=min_samples
            )

            labels = model.fit_predict(X)

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)

            silhouette = np.nan
            db_index = np.nan

            # Exclude noise when evaluating cluster separation
            mask = labels != -1
            valid_labels = labels[mask]
            valid_X = X[mask]

            if 1 < len(set(valid_labels)) < len(valid_labels):
                silhouette = silhouette_score(
                    valid_X, valid_labels
                )

                db_index = davies_bouldin_score(
                    valid_X, valid_labels
                )

            all_results.append({
                "Dataset": dataset,
                "Eps": eps,
                "Min_Samples": min_samples,
                "Clusters": n_clusters,
                "Noise_Points": n_noise,
                "Silhouette_Score": silhouette,
                "Davies_Bouldin_Index": db_index
            })

            print(
                f"eps={eps}, min_samples={min_samples} | "
                f"Clusters={n_clusters}, Noise={n_noise}, "
                f"Silhouette={silhouette:.4f}"
                if not np.isnan(silhouette)
                else
                f"eps={eps}, min_samples={min_samples} | "
                f"Clusters={n_clusters}, Noise={n_noise}, "
                f"Silhouette=Not applicable"
            )

# Save all parameter experiments
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    RESULTS_DIR / "dbscan_evaluation_results.csv",
    index=False
)

print("\nDBSCAN evaluation results saved successfully!")
