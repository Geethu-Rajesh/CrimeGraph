
import pandas as pd
from pathlib import Path
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Criminal Network Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# LOAD CUSTOM CSS
# --------------------------------------------------
CSS_PATH = Path(__file__).parent / "style.css"

if CSS_PATH.exists():
    with open(CSS_PATH, encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

DATASETS = {
    "Meetings": "meetings",
    "Phone Calls": "phone_calls",
    "Sicilian Mafia": "sicilian_mafia"
}

dataset = None

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------
@st.cache_data
def load_csv(filename):
    file_path = RESULTS_DIR / filename

    if file_path.exists():
        return pd.read_csv(file_path)

    return None


def get_dataset_row(df, column, value):
    if df is None or column not in df.columns:
        return None

    def normalize(text):
        return str(text).strip().lower().replace("_", " ")

    matched = df[
        df[column].astype(str).apply(normalize)
        == normalize(value)
    ]

    if not matched.empty:
        return matched.iloc[0]

    return None


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
st.sidebar.markdown("## NETWORK INTELLIGENCE")
st.sidebar.caption("CrimeGraph – Network Intelligence System")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Network Analysis",
        "Community Detection",
        "Clustering Analysis",
        "Model Evaluation",
        "Cross-Dataset Comparison"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### DATASET")

dataset = st.sidebar.selectbox(
    "Select Dataset",
    list(DATASETS.keys())
)

dataset_key = DATASETS[dataset]

# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------
st.markdown("""
<div class="dashboard-header">
    <div class="dashboard-eyebrow">
        NETWORK INTELLIGENCE SYSTEM
    </div>
    <div class="dashboard-title">
        CrimeGraph – Network Intelligence System
    </div>
    <div class="dashboard-subtitle">
        Unsupervised Learning • Network Science • Community Detection
    </div>
</div>
""", unsafe_allow_html=True)

st.subheader(page)
st.caption(f"Currently viewing: {dataset}")

# --------------------------------------------------
# LOAD COMMON RESULTS
# --------------------------------------------------
eda_df = load_csv("network_eda_summary.csv")
community_df = load_csv("community_detection_summary.csv")
centrality_df = load_csv(f"{dataset_key}_centrality.csv")
communities_df = load_csv(f"{dataset_key}_communities.csv")

eda_row = get_dataset_row(eda_df, "Network", dataset)
community_row = get_dataset_row(community_df, "Dataset", dataset)

# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------
if page == "Overview":

    st.markdown("### Network Overview")
    st.caption(
        "Key structural statistics and network intelligence indicators."
    )

    if eda_row is None:
        st.error("Could not find this dataset in network_eda_summary.csv.")

    else:
        nodes = int(eda_row["Nodes"])
        edges = int(eda_row["Undirected_Edges"])
        density = float(eda_row["Density"])
        components = int(eda_row["Connected_Components"])

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Nodes", f"{nodes:,}")
        col2.metric("Undirected Edges", f"{edges:,}")
        col3.metric("Network Density", f"{density:.4f}")
        col4.metric("Connected Components", components)

        st.divider()

        st.markdown("### Network Characteristics")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Connectivity")
            st.write(
                f"**Largest Component:** "
                f"{int(eda_row['Largest_Component'])} nodes"
            )
            st.write(
                f"**Average Degree:** "
                f"{float(eda_row['Average_Degree']):.3f}"
            )
            st.write(
                f"**Average Weighted Degree:** "
                f"{float(eda_row['Average_Weighted_Degree']):.3f}"
            )

        with col2:
            st.markdown("#### Interaction Structure")
            st.write(
                f"**Directed Edges:** "
                f"{int(eda_row['Directed_Edges'])}"
            )
            st.write(
                f"**Average Clustering:** "
                f"{float(eda_row['Average_Clustering']):.4f}"
            )
            st.write(
                f"**Average Edge Weight:** "
                f"{float(eda_row['Average_Weight']):.3f}"
            )

        st.divider()

        if community_row is not None:
            st.markdown("### Community Detection Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Detected Communities",
                int(community_row["Number_of_Communities"])
            )

            col2.metric(
                "Modularity",
                f"{float(community_row['Modularity']):.4f}"
            )

            col3.metric(
                "Largest Community",
                int(community_row["Largest_Component_Size"])
                if "Largest_Component_Size" in community_row.index
                else "N/A"
            )

        st.divider()

        st.markdown("### Top 10 Structurally Connected Nodes")

        if centrality_df is not None:
            top_nodes = centrality_df.nlargest(
                10, "Degree_Centrality"
            )

            st.bar_chart(
                top_nodes.set_index("Node")["Degree_Centrality"],
                height=300
            )

            st.dataframe(
                top_nodes[
                    [
                        "Node",
                        "Degree_Centrality",
                        "Betweenness_Centrality",
                        "Closeness_Centrality",
                        "Weighted_Degree",
                        "Role"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Centrality results are unavailable.")

# --------------------------------------------------
# OTHER PAGES - TO BE IMPLEMENTED
# --------------------------------------------------

elif page == "Network Analysis":

    st.markdown("### Network Centrality Analysis")
    st.caption(
        "Explore the structural importance and connectivity "
        "of individual nodes."
    )

    if centrality_df is None:
        st.error("Centrality data is unavailable for this dataset.")

    else:
        centrality_metrics = {
            "Degree Centrality": "Degree_Centrality",
            "Betweenness Centrality": "Betweenness_Centrality",
            "Closeness Centrality": "Closeness_Centrality",
            "Weighted Degree": "Weighted_Degree"
        }

        selected_metric = st.selectbox(
            "Select Centrality Metric",
            list(centrality_metrics.keys())
        )

        metric_column = centrality_metrics[selected_metric]

        top_n = st.slider(
            "Number of Top Nodes",
            min_value=5,
            max_value=30,
            value=10
        )

        ranked_data = centrality_df.nlargest(
            top_n, metric_column
        )

        st.markdown(f"#### Top {top_n} Nodes — {selected_metric}")

        st.bar_chart(
            ranked_data.set_index("Node")[metric_column],
            height=400
        )

        st.divider()

        st.markdown("### Node Centrality Rankings")

        st.dataframe(
            ranked_data.sort_values(
                metric_column, ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )



elif page == "Community Detection":

    st.markdown("### Community Detection Analysis")
    st.caption(
        "Explore detected communities and their structural distribution."
    )

    if community_row is None or communities_df is None:
        st.error("Community detection results are unavailable.")

    else:
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Communities",
            int(community_row["Number_of_Communities"])
        )

        col2.metric(
            "Modularity Score",
            f"{float(community_row['Modularity']):.4f}"
        )

        col3.metric(
            "Total Nodes",
            int(community_row["Nodes"])
        )

        st.divider()

        st.markdown("### Community Size Distribution")

        community_sizes = (
            communities_df.groupby("Community_ID")
            .size()
            .reset_index(name="Nodes")
        )

        st.bar_chart(
            community_sizes.set_index("Community_ID")["Nodes"],
            height=350
        )

        st.divider()

        st.markdown("### Community Membership")

        selected_community = st.selectbox(
            "Select Community",
            sorted(communities_df["Community_ID"].unique())
        )

        members = communities_df[
            communities_df["Community_ID"] == selected_community
        ]

        st.metric("Members in Selected Community", len(members))

        st.dataframe(
            members[["Node", "Community_ID", "Community_Size", "Role"]],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.markdown("### Complete Community Assignment")

        st.dataframe(
            communities_df,
            use_container_width=True,
            hide_index=True
        )



elif page == "Clustering Analysis":

    st.markdown("### Unsupervised Clustering Analysis")
    st.caption(
        "Explore node clusters identified by different machine learning algorithms."
    )

    algorithms = {
        "K-Means": "kmeans",
        "Hierarchical": "hierarchical",
        "DBSCAN": "dbscan"
    }

    selected_algorithm = st.selectbox(
        "Select Clustering Algorithm",
        list(algorithms.keys())
    )

    algorithm_key = algorithms[selected_algorithm]

    cluster_file = (
        f"{dataset_key}_{algorithm_key}_clusters.csv"
    )

    cluster_df = load_csv(cluster_file)

    if cluster_df is None:
        st.error(f"Could not find {cluster_file}")

    else:
        st.markdown("### Cluster Assignment Data")

        st.metric("Total Nodes", len(cluster_df))

        possible_cluster_columns = [
            col for col in cluster_df.columns
            if "cluster" in col.lower()
        ]

        if possible_cluster_columns:
            cluster_column = possible_cluster_columns[-1]

            cluster_counts = (
                cluster_df[cluster_column]
                .value_counts()
                .sort_index()
            )

            st.markdown("### Cluster Size Distribution")

            st.bar_chart(cluster_counts, height=350)

            st.write(
                f"**Number of groups (excluding noise):** "
                f"{cluster_df[cluster_column].nunique() - int(
                    cluster_df[cluster_column].astype(str).str.lower()
                    .isin(['-1', 'noise']).any()
                )}"
            )

        st.divider()

        st.markdown("### PCA Cluster Visualization")

        image_path = RESULTS_DIR / (
            f"{dataset_key}_{algorithm_key.lower()}_pca.png"
        )
        image_algorithm = {
                  "kmeans": "k-means",
                  "hierarchical": "hierarchical",
                  "dbscan": "dbscan"
                }

        image_path = RESULTS_DIR / (
        f"{dataset_key}_{image_algorithm[algorithm_key]}_pca.png"
        )

        if image_path.exists():
            st.image(
                str(image_path),
                caption=f"{dataset} — {selected_algorithm} PCA",
                use_container_width=True
            )
        else:
            st.warning("PCA visualization not found.")

        st.divider()

        st.markdown("### Node Cluster Assignments")

        st.dataframe(
            cluster_df,
            use_container_width=True,
            hide_index=True
        )





elif page == "Model Evaluation":

    st.markdown("### Model Performance Evaluation")
    st.caption(
        "Compare clustering algorithms using internal validation metrics."
    )

    # Evaluation result files
    evaluation_files = {
        "K-Means": "kmeans_evaluation_results.csv",
        "Hierarchical": "hierarchical_evaluation_results.csv",
        "DBSCAN": "dbscan_evaluation_results.csv"
    }

    # Selected DBSCAN configurations
    selected_dbscan = {
        "Meetings": {
            "Eps": 1.0,
            "Min_Samples": 3
        },
        "Phone Calls": {
            "Eps": 1.2,
            "Min_Samples": 3
        },
        "Sicilian Mafia": {
            "Eps": 1.2,
            "Min_Samples": 3
        }
    }

    evaluation_data = []

    # Load and compare algorithm results
    for algorithm, filename in evaluation_files.items():

        df = load_csv(filename)

        if df is not None:

            if algorithm == "DBSCAN":

                config = selected_dbscan[dataset]

                normalized_dataset = (
                    df["Dataset"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .str.replace("_", " ", regex=False)
                )

                matched = df[
                    (normalized_dataset == dataset.lower()) &
                    (df["Eps"] == config["Eps"]) &
                    (df["Min_Samples"] == config["Min_Samples"])
                ]

                row = matched.iloc[0] if not matched.empty else None

            else:

                row = get_dataset_row(
                    df,
                    "Dataset",
                    dataset
                )

            if row is not None:

                evaluation_data.append({
                    "Algorithm": algorithm,
                    **row.to_dict()
                })

    # Display comparison
    if not evaluation_data:

        st.error(
            "No evaluation results found for this dataset."
        )

    else:

        evaluation_df = pd.DataFrame(evaluation_data)

        st.markdown("### Algorithm Comparison")

        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Metric comparison charts
        metrics = [
            "Silhouette_Score",
            "Davies_Bouldin_Index",
            "Calinski_Harabasz_Score"
        ]

        for metric in metrics:

            if metric in evaluation_df.columns:

                chart_data = evaluation_df[
                    ["Algorithm", metric]
                ].dropna()

                if not chart_data.empty:

                    st.markdown(
                        f"### {metric.replace('_', ' ')}"
                    )

                    chart_data = chart_data.set_index(
                        "Algorithm"
                    )

                    st.bar_chart(
                        chart_data,
                        height=300
                    )

        st.divider()

        # Best performing algorithms
        st.markdown("### Best Performing Results")

        col1, col2, col3 = st.columns(3)

        valid_silhouette = evaluation_df.dropna(
            subset=["Silhouette_Score"]
        )

        valid_db = evaluation_df.dropna(
            subset=["Davies_Bouldin_Index"]
        )

        valid_ch = evaluation_df.dropna(
            subset=["Calinski_Harabasz_Score"]
        )

        if not valid_silhouette.empty:

            best_silhouette = valid_silhouette.loc[
                valid_silhouette["Silhouette_Score"].idxmax()
            ]

            col1.metric(
                "Best Silhouette",
                best_silhouette["Algorithm"],
                f"{best_silhouette['Silhouette_Score']:.4f}"
            )

        if not valid_db.empty:

            best_db = valid_db.loc[
                valid_db["Davies_Bouldin_Index"].idxmin()
            ]

            col2.metric(
                "Lowest Davies-Bouldin",
                best_db["Algorithm"],
                f"{best_db['Davies_Bouldin_Index']:.4f}"
            )

        if not valid_ch.empty:

            best_ch = valid_ch.loc[
                valid_ch["Calinski_Harabasz_Score"].idxmax()
            ]

            col3.metric(
                "Highest Calinski-Harabasz",
                best_ch["Algorithm"],
                f"{best_ch['Calinski_Harabasz_Score']:.4f}"
            )


elif page == "Cross-Dataset Comparison":

    st.caption(
        "Compare network structures and community characteristics "
        "across all three criminal interaction networks."
    )

    # Load network-level statistics
    eda_df = load_csv("network_eda_summary.csv")
    community_df = load_csv("community_detection_summary.csv")

    if eda_df is None or community_df is None:

        st.error("Required comparison result files are missing.")

    else:

        # Normalize dataset names for matching
        eda_df["Dataset_Normalized"] = (
            eda_df["Network"]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace("_", " ", regex=False)
        )

        community_df["Dataset_Normalized"] = (
            community_df["Dataset"]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace("_", " ", regex=False)
        )

        # Create a combined comparison table
        comparison_df = pd.merge(
            eda_df,
            community_df,
            on="Dataset_Normalized",
            how="left",
            suffixes=("_Network", "_Community")
        )

        st.markdown("### Network Structure Comparison")

        network_metrics = [
            "Nodes",
            "Directed_Edges",
            "Density",
            "Average_Degree",
            "Average_Weighted_Degree"
        ]

        for metric in network_metrics:

            if metric in comparison_df.columns:

                st.markdown(
                    f"#### {metric.replace('_', ' ')}"
                )

                chart_data = comparison_df[
                    ["Network", metric]
                ].dropna()

                if not chart_data.empty:

                    st.bar_chart(
                        chart_data.set_index("Network"),
                        height=250
                    )

        st.divider()

        st.markdown("### Community Detection Comparison")

        community_metrics = [
            "Number_of_Communities",
            "Modularity",
            "Largest_Component_Size"
        ]

        for metric in community_metrics:

            if metric in comparison_df.columns:

                st.markdown(
                    f"#### {metric.replace('_', ' ')}"
                )

                chart_data = comparison_df[
                    ["Network", metric]
                ].dropna()

                if not chart_data.empty:

                    st.bar_chart(
                        chart_data.set_index("Network"),
                        height=250
                    )

        st.divider()

        st.markdown("### Complete Dataset Comparison")

        display_columns = [
            "Network",
            "Nodes",
            "Directed_Edges",
            "Undirected_Edges",
            "Density",
            "Average_Degree",
            "Average_Weighted_Degree",
            "Connected_Components",
            "Largest_Component",
            "Average_Clustering",
            "Number_of_Communities",
            "Modularity",
            "Largest_Component_Size"
        ]

        available_columns = [
            col for col in display_columns
            if col in comparison_df.columns
        ]

        st.dataframe(
            comparison_df[available_columns],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.markdown("### Clustering Performance Comparison")

        # Load evaluation files
        kmeans_df = load_csv("kmeans_evaluation_results.csv")
        hierarchical_df = load_csv("hierarchical_evaluation_results.csv")
        dbscan_df = load_csv("dbscan_evaluation_results.csv")

        # Selected DBSCAN configurations
        selected_dbscan = {
            "Meetings": {"Eps": 1.0, "Min_Samples": 3},
            "Phone Calls": {"Eps": 1.2, "Min_Samples": 3},
            "Sicilian Mafia": {"Eps": 1.2, "Min_Samples": 3}
        }

        clustering_results = []

        for dataset_name, dataset_key in DATASETS.items():

            # K-Means
            if kmeans_df is not None:

                row = get_dataset_row(
                    kmeans_df,
                    "Dataset",
                    dataset_name
                )

                if row is not None:
                    clustering_results.append({
                        "Dataset": dataset_name,
                        "Algorithm": "K-Means",
                        "Silhouette_Score": row["Silhouette_Score"],
                        "Davies_Bouldin_Index": row["Davies_Bouldin_Index"],
                        "Calinski_Harabasz_Score": row["Calinski_Harabasz_Score"]
                    })

            # Hierarchical
            if hierarchical_df is not None:

                row = get_dataset_row(
                    hierarchical_df,
                    "Dataset",
                    dataset_name
                )

                if row is not None:
                    clustering_results.append({
                        "Dataset": dataset_name,
                        "Algorithm": "Hierarchical",
                        "Silhouette_Score": row["Silhouette_Score"],
                        "Davies_Bouldin_Index": row["Davies_Bouldin_Index"],
                        "Calinski_Harabasz_Score": row["Calinski_Harabasz_Score"]
                    })

            # DBSCAN
            if dbscan_df is not None:

                config = selected_dbscan[dataset_name]

                normalized_names = (
                    dbscan_df["Dataset"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .str.replace("_", " ", regex=False)
                )

                matched = dbscan_df[
                    (normalized_names == dataset_name.lower()) &
                    (dbscan_df["Eps"] == config["Eps"]) &
                    (dbscan_df["Min_Samples"] == config["Min_Samples"])
                ]

                if not matched.empty:

                    row = matched.iloc[0]

                    clustering_results.append({
                        "Dataset": dataset_name,
                        "Algorithm": "DBSCAN",
                        "Silhouette_Score": row["Silhouette_Score"],
                        "Davies_Bouldin_Index": row["Davies_Bouldin_Index"],
                        "Calinski_Harabasz_Score": None
                    })

        if clustering_results:

            clustering_df = pd.DataFrame(clustering_results)

            # Metric comparison charts
            clustering_metrics = [
                "Silhouette_Score",
                "Davies_Bouldin_Index",
                "Calinski_Harabasz_Score"
            ]

            for metric in clustering_metrics:

                st.markdown(
                    f"#### {metric.replace('_', ' ')}"
                )

                pivot_df = clustering_df.pivot(
                    index="Dataset",
                    columns="Algorithm",
                    values=metric
                )

                st.bar_chart(
                    pivot_df,
                    height=300
                )

            st.markdown("### Clustering Results Table")

            st.dataframe(
                clustering_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Clustering evaluation results are unavailable."
            )

