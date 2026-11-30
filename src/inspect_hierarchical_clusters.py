
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

datasets = ["meetings", "phone_calls", "sicilian_mafia"]

for dataset in datasets:

    print("\n" + "=" * 50)
    print(dataset.upper())
    print("=" * 50)

    df = pd.read_csv(
        RESULTS_DIR / f"{dataset}_hierarchical_clusters.csv"
    )

    print(
        df["Hierarchical_Cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )
