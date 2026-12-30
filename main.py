"""Main Entry Point: Runs all 6 E-Commerce Product Data Analysis Tasks."""

import argparse
import json
from pathlib import Path

from src.data_loader import load_ecommerce_data
from src.task1_segmentation import run_product_segmentation
from src.task2_discount_rating import run_discount_rating_analysis
from src.task3_sentiment_analysis import run_sentiment_analysis
from src.task4_product_ranking import run_product_ranking
from src.task5_anomaly_detection import run_anomaly_detection
from src.task6_predictive_modeling import run_predictive_rating_analysis


def generate_executive_summary(results: dict, output_path: Path) -> None:
    """Write a consolidated Markdown executive summary of all 6 tasks."""
    t1 = results["task1"]
    t2 = results["task2"]
    t3 = results["task3"]
    t4 = results["task4"]
    t5 = results["task5"]
    t6 = results["task6"]

    lines = [
        "# E-Commerce Product Data Analysis — Executive Summary",
        "",
        "## 1. Product Segmentation (K-Means vs Agglomerative)",
        f"- **Optimal Clusters (k):** {t1['optimal_k']}",
        f"- **K-Means Silhouette:** {t1['kmeans_silhouette']} (Davies-Bouldin: {t1['kmeans_davies_bouldin']})",
        f"- **Agglomerative Silhouette:** {t1['agglomerative_silhouette']} (Davies-Bouldin: {t1['agglomerative_davies_bouldin']})",
        f"- **Cluster Agreement (ARI):** {t1['adjusted_rand_index']}",
        f"- **Top Commercial Potential Cluster:** Cluster {t1['top_commercial_cluster']}",
        "",
        "## 2. Discount–Rating Relationship",
        f"- **Pearson r:** {t2['pearson_r']} (p = {t2['pearson_p']})",
        f"- **Spearman rho:** {t2['spearman_rho']} (p = {t2['spearman_p']})",
        f"- **High (>=50%) vs Low (<50%) Discount Welch t-test:** t = {t2['high_vs_low_ttest_t']} (p = {t2['high_vs_low_ttest_p']})",
        f"- **ANOVA across Discount Tiers:** F = {t2['anova_f']} (p = {t2['anova_p']})",
        f"- **Multiple OLS Regression:** R² = {t2['ols_r2']}, Adjusted R² = {t2['ols_adj_r2']}",
        "",
        "## 3. Review-Based Sentiment Analysis",
        f"- **Total Reviews Analyzed:** {t3['total_reviews']} (URLs cleaned from {t3['urls_cleaned_from_reviews']} reviews)",
        f"- **Sentiment Distribution:** {t3['sentiment_counts']}",
        f"- **TF-IDF + Logistic Regression 5-Fold CV Accuracy:** {t3['tfidf_logreg_cv_accuracy']}",
        f"- **Rating vs Sentiment Mismatches:** {t3['high_rating_negative_review_count']} High-Rating/Negative-Review, {t3['low_rating_positive_review_count']} Low-Rating/Positive-Review",
        "",
        "## 4. Product Ranking Model",
        f"- **Duplicate Product IDs Removed:** {t4['duplicates_removed']} (from {t4['initial_rows']} rows -> {t4['unique_products']} unique products)",
        f"- **Bayesian Rating Parameters:** Catalog Mean C = {t4['bayesian_mean_C']}, Min Votes Threshold m = {t4['bayesian_min_votes_m']}",
        f"- **Top Ranked Product:** {t4['top10'].iloc[0]['product_name']} (Score: {t4['top10'].iloc[0]['ranking_score']})",
        "",
        "## 5. Anomaly & Outlier Detection (IQR + Isolation Forest)",
        f"- **IQR Outliers (any feature):** {t5['iqr_any_outlier_count']} products",
        f"- **Isolation Forest Anomalies:** {t5['isolation_forest_anomalies']} products",
        f"- **Business Anomaly Breakdown:** {t5['anomaly_category_counts']}",
        "",
        "## 6. Predictive Rating Analysis",
        f"- **Best Performing Model:** {t6['best_model']}",
        "- **Model Comparison:**",
        "",
        "| " + " | ".join(t6["model_comparison"].columns) + " |",
        "| " + " | ".join(["---"] * len(t6["model_comparison"].columns)) + " |",
        *[
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in t6["model_comparison"].itertuples(index=False, name=None)
        ],
        "",
        "---",
        "All charts are saved in `outputs/figures/` and detailed tables in `outputs/tables/`.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_all(csv_path: str = "data/ecommerce_products.csv", output_dir: str = "outputs") -> dict:
    """Execute the full 6-task pipeline."""
    print(f"Loading dataset from {csv_path}...")
    df = load_ecommerce_data(csv_path)
    print(f"Loaded {len(df)} records ({df['product_id'].nunique()} unique product IDs).")

    print("Running Task 1: Product Segmentation...")
    t1 = run_product_segmentation(df, output_dir=output_dir)

    print("Running Task 2: Discount-Rating Relationship...")
    t2 = run_discount_rating_analysis(df, output_dir=output_dir)

    print("Running Task 3: Review-Based Sentiment Analysis...")
    t3 = run_sentiment_analysis(df, output_dir=output_dir)

    print("Running Task 4: Product Ranking Model...")
    t4 = run_product_ranking(df, output_dir=output_dir)

    print("Running Task 5: Anomaly & Outlier Detection...")
    t5 = run_anomaly_detection(df, output_dir=output_dir)

    print("Running Task 6: Predictive Rating Analysis...")
    t6 = run_predictive_rating_analysis(t3["df_with_sentiment"], output_dir=output_dir)

    results = {"task1": t1, "task2": t2, "task3": t3, "task4": t4, "task5": t5, "task6": t6}
    metrics_payload = {
        "task1": {
            "optimal_k": t1["optimal_k"],
            "kmeans_silhouette": t1["kmeans_silhouette"],
            "kmeans_davies_bouldin": t1["kmeans_davies_bouldin"],
            "agglomerative_silhouette": t1["agglomerative_silhouette"],
            "agglomerative_davies_bouldin": t1["agglomerative_davies_bouldin"],
            "adjusted_rand_index": t1["adjusted_rand_index"],
            "top_commercial_cluster": t1["top_commercial_cluster"],
        },
        "task2": {
            "pearson_r": t2["pearson_r"],
            "pearson_p": t2["pearson_p"],
            "spearman_rho": t2["spearman_rho"],
            "spearman_p": t2["spearman_p"],
            "high_vs_low_ttest_t": t2["high_vs_low_ttest_t"],
            "high_vs_low_ttest_p": t2["high_vs_low_ttest_p"],
            "mann_whitney_p": t2["mann_whitney_p"],
            "anova_f": t2["anova_f"],
            "anova_p": t2["anova_p"],
            "kruskal_p": t2["kruskal_p"],
            "ols_r2": t2["ols_r2"],
            "ols_adj_r2": t2["ols_adj_r2"],
        },
        "task3": {
            "total_reviews": t3["total_reviews"],
            "urls_cleaned_from_reviews": t3["urls_cleaned_from_reviews"],
            "sentiment_counts": t3["sentiment_counts"],
            "tfidf_logreg_cv_accuracy": t3["tfidf_logreg_cv_accuracy"],
            "high_rating_negative_review_count": t3["high_rating_negative_review_count"],
            "low_rating_positive_review_count": t3["low_rating_positive_review_count"],
            "top_negative_terms": t3["top_negative_terms"],
        },
        "task4": {
            "initial_rows": t4["initial_rows"],
            "unique_products": t4["unique_products"],
            "duplicates_removed": t4["duplicates_removed"],
            "bayesian_mean_C": t4["bayesian_mean_C"],
            "bayesian_min_votes_m": t4["bayesian_min_votes_m"],
        },
        "task5": {
            "total_unique_products": t5["total_unique_products"],
            "iqr_any_outlier_count": t5["iqr_any_outlier_count"],
            "isolation_forest_anomalies": t5["isolation_forest_anomalies"],
            "anomaly_category_counts": t5["anomaly_category_counts"],
        },
        "task6": {
            "best_model": t6["best_model"],
            "residual_mean": t6["residual_mean"],
            "residual_std": t6["residual_std"],
        },
    }
    (Path(output_dir) / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    summary_path = Path(output_dir) / "executive_summary.md"
    generate_executive_summary(results, summary_path)
    print(f"Pipeline complete! Executive summary written to {summary_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run E-Commerce Product Data Analysis Pipeline")
    parser.add_argument("--data", default="data/ecommerce_products.csv", help="Path to CSV dataset")
    parser.add_argument("--out", default="outputs", help="Output directory for figures and tables")
    args = parser.parse_args()
    run_all(csv_path=args.data, output_dir=args.out)
