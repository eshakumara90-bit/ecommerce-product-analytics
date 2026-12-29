"""Task 1: Product Segmentation using K-Means & Agglomerative Clustering."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler


def run_product_segmentation(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs",
    k_range: range = range(2, 10),
    random_state: int = 42,
) -> dict:
    """Perform product segmentation with K-Means and compare with Agglomerative Clustering."""
    out = Path(output_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate by product_id for product-level segmentation
    work_df = df.drop_duplicates(subset=["product_id"]).copy().reset_index(drop=True)

    # Log-transform skewed monetary/count features before scaling
    feat_df = pd.DataFrame({
        "log_discounted_price": np.log1p(work_df["discounted_price"].clip(lower=0)),
        "discount_percentage": work_df["discount_percentage"].clip(0, 100),
        "rating": work_df["rating"].clip(1, 5),
        "log_rating_count": np.log1p(work_df["rating_count"].clip(lower=0)),
    })

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df)

    # Elbow Method & Silhouette Score across k_range
    inertias = []
    silhouettes = []
    k_values = list(k_range)
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, labels)))

    # Select optimal k (prefer k >= 3 if silhouette is close, else max silhouette)
    best_idx = int(np.argmax(silhouettes))
    optimal_k = k_values[best_idx]

    # Fit final K-Means
    kmeans_final = KMeans(n_clusters=optimal_k, n_init=15, random_state=random_state)
    work_df["kmeans_cluster"] = kmeans_final.fit_predict(X_scaled)
    km_sil = float(silhouette_score(X_scaled, work_df["kmeans_cluster"]))
    km_dbi = float(davies_bouldin_score(X_scaled, work_df["kmeans_cluster"]))

    # Fit comparison algorithm: Agglomerative Clustering
    agg_final = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward")
    work_df["agg_cluster"] = agg_final.fit_predict(X_scaled)
    agg_sil = float(silhouette_score(X_scaled, work_df["agg_cluster"]))
    agg_dbi = float(davies_bouldin_score(X_scaled, work_df["agg_cluster"]))
    ari_score = float(adjusted_rand_score(work_df["kmeans_cluster"], work_df["agg_cluster"]))

    # Cluster profiling in original business units
    profile = (
        work_df.groupby("kmeans_cluster")
        .agg(
            product_count=("product_id", "count"),
            avg_discounted_price=("discounted_price", "mean"),
            avg_discount_pct=("discount_percentage", "mean"),
            avg_rating=("rating", "mean"),
            median_rating_count=("rating_count", "median"),
            avg_rating_count=("rating_count", "mean"),
        )
        .round(2)
        .reset_index()
    )

    # Identify commercial potential: high rating & strong demand or high margin potential
    profile["commercial_score"] = (
        (profile["avg_rating"] / 5.0) * 0.5
        + (np.log1p(profile["median_rating_count"]) / np.log1p(profile["median_rating_count"]).max()) * 0.3
        + ((100 - profile["avg_discount_pct"]) / 100.0) * 0.2
    ).round(3)
    profile = profile.sort_values("commercial_score", ascending=False).reset_index(drop=True)
    profile.to_csv(table_dir / "task1_cluster_summary.csv", index=False)

    # Figure 1: Elbow & Silhouette plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(k_values, inertias, marker="o", linewidth=2, color="#2563eb")
    axes[0].axvline(optimal_k, color="#dc2626", linestyle="--", label=f"Optimal k={optimal_k}")
    axes[0].set_title("Elbow Method (K-Means Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(k_values, silhouettes, marker="s", linewidth=2, color="#059669")
    axes[1].axvline(optimal_k, color="#dc2626", linestyle="--", label=f"Optimal k={optimal_k} (Sil={km_sil:.3f})")
    axes[1].set_title("Silhouette Score vs Number of Clusters")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "task1_elbow_silhouette.png", dpi=150)
    plt.close(fig)

    # Figure 2: PCA 2D projection comparing K-Means vs Agglomerative
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.scatterplot(
        x=coords[:, 0], y=coords[:, 1],
        hue=work_df["kmeans_cluster"].astype(str),
        palette="tab10", alpha=0.65, s=28, ax=axes[0],
    )
    axes[0].set_title(f"K-Means Clusters (k={optimal_k}, Sil={km_sil:.3f})")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[0].legend(title="Cluster", loc="best")

    sns.scatterplot(
        x=coords[:, 0], y=coords[:, 1],
        hue=work_df["agg_cluster"].astype(str),
        palette="tab10", alpha=0.65, s=28, ax=axes[1],
    )
    axes[1].set_title(f"Agglomerative Clusters (k={optimal_k}, Sil={agg_sil:.3f}, ARI={ari_score:.3f})")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[1].legend(title="Cluster", loc="best")

    plt.tight_layout()
    plt.savefig(fig_dir / "task1_cluster_comparison.png", dpi=150)
    plt.close(fig)

    return {
        "optimal_k": optimal_k,
        "kmeans_silhouette": round(km_sil, 4),
        "kmeans_davies_bouldin": round(km_dbi, 4),
        "agglomerative_silhouette": round(agg_sil, 4),
        "agglomerative_davies_bouldin": round(agg_dbi, 4),
        "adjusted_rand_index": round(ari_score, 4),
        "top_commercial_cluster": int(profile.iloc[0]["kmeans_cluster"]),
        "cluster_profile": profile,
    }
