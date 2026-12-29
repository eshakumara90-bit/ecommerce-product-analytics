"""Task 4: Product Ranking Model."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _minmax(series: pd.Series) -> pd.Series:
    """Min-max normalize a series to [0, 1]."""
    s_min = series.min()
    s_max = series.max()
    if np.isclose(s_max, s_min):
        return pd.Series(0.5, index=series.index)
    return (series - s_min) / (s_max - s_min)


def run_product_ranking(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs",
    weights: dict[str, float] | None = None,
) -> dict:
    """Deduplicate products, compute Bayesian-adjusted ratings, normalize features, and rank Top 10."""
    out = Path(output_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    if weights is None:
        weights = {
            "adjusted_rating": 0.45,
            "popularity": 0.25,
            "discount": 0.20,
            "price_value": 0.10,
        }

    initial_rows = len(df)
    # Remove duplicate product IDs (keep record with highest rating_count)
    dedup_df = (
        df.sort_values("rating_count", ascending=False)
        .drop_duplicates(subset=["product_id"], keep="first")
        .copy()
        .reset_index(drop=True)
    )
    duplicates_removed = initial_rows - len(dedup_df)

    # Exclude obvious pricing database errors from top commercial ranking
    valid_df = dedup_df[dedup_df["discounted_price"] <= dedup_df["actual_price"]].copy().reset_index(drop=True)

    # Bayesian / IMDB-style weighted rating adjustment
    C = float(valid_df["rating"].mean())
    m = float(valid_df["rating_count"].quantile(0.25))
    v = valid_df["rating_count"]
    R = valid_df["rating"]
    valid_df["adjusted_rating"] = ((v / (v + m)) * R + (m / (v + m)) * C).round(4)

    # Feature normalization
    valid_df["norm_adj_rating"] = _minmax(valid_df["adjusted_rating"])
    valid_df["norm_popularity"] = _minmax(np.log1p(valid_df["rating_count"].clip(lower=0)))
    valid_df["norm_discount"] = _minmax(valid_df["discount_percentage"].clip(0, 100))
    valid_df["norm_price_value"] = 1.0 - _minmax(np.log1p(valid_df["discounted_price"].clip(lower=0)))

    # Weighted composite ranking score (0 to 100 scale)
    valid_df["ranking_score"] = (
        weights["adjusted_rating"] * valid_df["norm_adj_rating"]
        + weights["popularity"] * valid_df["norm_popularity"]
        + weights["discount"] * valid_df["norm_discount"]
        + weights["price_value"] * valid_df["norm_price_value"]
    ) * 100.0
    valid_df["ranking_score"] = valid_df["ranking_score"].round(2)

    ranked_df = valid_df.sort_values("ranking_score", ascending=False).reset_index(drop=True)
    ranked_df["rank"] = np.arange(1, len(ranked_df) + 1)

    cols = [
        "rank", "product_id", "product_name", "category",
        "discounted_price", "actual_price", "discount_percentage",
        "rating", "rating_count", "adjusted_rating", "ranking_score",
    ]
    top10 = ranked_df[cols].head(10).copy()
    top10.to_csv(table_dir / "task4_top10_products.csv", index=False)
    ranked_df[cols].to_csv(table_dir / "task4_ranked_catalog.csv", index=False)

    # Plot Top 10 Products
    fig, ax = plt.subplots(figsize=(11, 6))
    labels = [f"#{r['rank']} {r['product_name'][:32]} ({r['category'][:10]})" for _, r in top10.iloc[::-1].iterrows()]
    scores = top10.iloc[::-1]["ranking_score"].values
    bars = ax.barh(labels, scores, color="#2563eb")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_title("Top 10 Ranked E-Commerce Products (Composite Score)")
    ax.set_xlabel("Composite Ranking Score (0-100)")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(fig_dir / "task4_top10_ranking.png", dpi=150)
    plt.close(fig)

    return {
        "initial_rows": initial_rows,
        "unique_products": len(dedup_df),
        "duplicates_removed": duplicates_removed,
        "bayesian_mean_C": round(C, 3),
        "bayesian_min_votes_m": round(m, 1),
        "weights": weights,
        "top10": top10,
    }
