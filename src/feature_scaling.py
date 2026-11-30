
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = {
    "Meetings": "meetings_features.csv",
    "Phone Calls": "phone_calls_features.csv",
    "Sicilian Mafia": "sicilian_mafia_features.csv"
}

feature_columns = [
    "Degree_Centrality",
    "Weighted_Degree",
    "Betweenness_Centrality",
    "Closeness_Centrality",
    "Clustering_Coefficient"
]

for dataset_name, filename in datasets.items():

    print("\n" + "=" * 60)
    print(f"FEATURE SCALING: {dataset_name}")
    print("=" * 60)

    # Load feature dataset
    df = pd.read_csv(RESULTS_DIR / filename)

    # Extract numerical features
    X = df[feature_columns].copy()

    # Apply standard scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Create scaled dataframe
    scaled_df = pd.DataFrame(
        X_scaled,
        columns=feature_columns
    )

    # Preserve node IDs and roles as metadata
    scaled_df.insert(0, "Node", df["Node"])
    scaled_df["Role"] = df["Role"]

    # Save scaled dataset
    output_name = dataset_name.lower().replace(" ", "_")

    scaled_df.to_csv(
        RESULTS_DIR / f"{output_name}_scaled_features.csv",
        index=False
    )

    print(f"Original shape: {X.shape}")
    print(f"Scaled shape: {X_scaled.shape}")

    print("\nScaled feature means:")
    print(scaled_df[feature_columns].mean().round(4))

    print("\nScaled feature standard deviations:")
    print(scaled_df[feature_columns].std(ddof=0).round(4))

print("\nFeature scaling completed successfully!")
