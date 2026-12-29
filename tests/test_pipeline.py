"""Automated tests for the 6-task E-Commerce Product Data Analysis pipeline."""

from pathlib import Path
import pandas as pd

from src.generate_dataset import generate_ecommerce_dataset
from src.data_loader import load_ecommerce_data
from src.task1_segmentation import run_product_segmentation
from src.task2_discount_rating import run_discount_rating_analysis
from src.task3_sentiment_analysis import clean_review_text, compute_lexicon_sentiment, run_sentiment_analysis
from src.task4_product_ranking import run_product_ranking
from src.task5_anomaly_detection import run_anomaly_detection
from src.task6_predictive_modeling import run_predictive_rating_analysis


def test_review_cleaning_and_sentiment():
    dirty = "Great product! Visit https://spam.example.com/ref=1 <br>[Verified] not bad at all"
    cleaned = clean_review_text(dirty)
    assert "http" not in cleaned
    assert "<br>" not in cleaned
    assert "verified" not in cleaned

    score, label = compute_lexicon_sentiment("absolutely love this sturdy reliable product")
    assert label == "Positive"
    assert score > 0

    neg_score, neg_label = compute_lexicon_sentiment("terrible defective waste of money")
    assert neg_label == "Negative"
    assert neg_score < 0


def test_full_pipeline_end_to_end(tmp_path: Path):
    csv_path = tmp_path / "test_ecommerce.csv"
    out_dir = tmp_path / "outputs"

    generate_ecommerce_dataset(csv_path, n_unique_products=240, n_duplicates=20, seed=7)
    df = load_ecommerce_data(csv_path)
    assert len(df) == 260
    assert df["product_id"].nunique() == 240

    t1 = run_product_segmentation(df, output_dir=out_dir)
    assert t1["optimal_k"] >= 2
    assert -1.0 <= t1["kmeans_silhouette"] <= 1.0

    t2 = run_discount_rating_analysis(df, output_dir=out_dir)
    assert -1.0 <= t2["pearson_r"] <= 1.0
    assert 0.0 <= t2["ols_r2"] <= 1.0

    t3 = run_sentiment_analysis(df, output_dir=out_dir)
    assert t3["total_reviews"] == 260
    assert t3["urls_cleaned_from_reviews"] > 0

    t4 = run_product_ranking(df, output_dir=out_dir)
    assert t4["duplicates_removed"] == 20
    assert len(t4["top10"]) == 10

    t5 = run_anomaly_detection(df, output_dir=out_dir)
    assert t5["iqr_any_outlier_count"] > 0
    assert t5["isolation_forest_anomalies"] > 0

    t6 = run_predictive_rating_analysis(t3["df_with_sentiment"], output_dir=out_dir)
    assert len(t6["model_comparison"]) == 4
    assert (out_dir / "figures" / "task6_residual_analysis.png").exists()
