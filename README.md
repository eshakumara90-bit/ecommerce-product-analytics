# E-Commerce Product Data Analysis — Internship Project

A comprehensive, end-to-end Python data science and machine learning project analyzing e-commerce product pricing, discounts, customer ratings, and reviews across six core business tasks.

## Project Structure

```text
├── data/
│   └── ecommerce_products.csv          # Dataset (auto-generated or custom Kaggle Amazon CSV)
├── notebooks/
│   └── ecommerce_analysis_complete.ipynb # Interactive end-to-end Jupyter Notebook
├── outputs/
│   ├── executive_summary.md            # Consolidated findings across all 6 tasks
│   ├── figures/                        # High-resolution PNG charts
│   └── tables/                         # Exported CSV tables & rankings
├── src/
│   ├── generate_dataset.py             # Realistic e-commerce dataset generator
│   ├── data_loader.py                  # Currency/percentage parsing & cleaning
│   ├── task1_segmentation.py           # K-Means & Agglomerative Clustering
│   ├── task2_discount_rating.py        # Correlations, Hypothesis Tests & OLS Regression
│   ├── task3_sentiment_analysis.py     # Review Cleaning, Lexicon & TF-IDF Sentiment
│   ├── task4_product_ranking.py        # Deduplication, Bayesian Rating & Top-10 Ranking
│   ├── task5_anomaly_detection.py      # IQR & Isolation Forest Anomaly Categorization
│   └── task6_predictive_modeling.py    # Linear, Ridge, RF & Gradient Boosting Regressors
├── tests/
│   └── test_pipeline.py                # Automated pytest suite
├── main.py                             # CLI entry point running all 6 tasks
└── requirements.txt                    # Python dependencies
```

## The 6 Analytical Tasks

1. **Product Segmentation (`src/task1_segmentation.py`)**
   - Scales `discounted_price`, `discount_percentage`, `rating`, and `rating_count` (with `log1p` transforms for skewed distributions).
   - Selects optimal `k` using the **Elbow Method** and **Silhouette Score**.
   - Compares **K-Means** with **Agglomerative Clustering** via Silhouette Score, Davies-Bouldin Index, and Adjusted Rand Index (ARI), identifying clusters with strong commercial potential.

2. **Discount–Rating Relationship (`src/task2_discount_rating.py`)**
   - Evaluates **Pearson** and **Spearman** correlations with scatter plots and regression trend lines.
   - Performs **Welch's t-test**, **Mann-Whitney U test**, **One-Way ANOVA**, and **Kruskal-Wallis** tests across discount tiers.
   - Fits a **Multiple OLS Regression** model controlling for price, rating count, and product category, plus category-level correlation breakdowns.

3. **Review-Based Sentiment Analysis (`src/task3_sentiment_analysis.py`)**
   - Cleans customer reviews by stripping URLs, HTML tags/entities, bracketed tags, and noise.
   - Classifies reviews into **Positive**, **Neutral**, and **Negative** using a negation- and intensifier-aware lexicon scorer, validated with **TF-IDF + Logistic Regression** cross-validation.
   - Compares sentiment across categories, extracts top negative feedback terms, and flags **Rating vs. Sentiment mismatches**.

4. **Product Ranking Model (`src/task4_product_ranking.py`)**
   - Removes duplicate `product_id`s and filters invalid pricing records.
   - Computes **Bayesian / IMDB-style weighted ratings** adjusted for `rating_count`.
   - Applies Min-Max normalization and weighted scoring (45% adjusted rating, 25% popularity, 20% discount, 10% price competitiveness) to surface the **Top 10 Products**.

5. **Anomaly and Outlier Detection (`src/task5_anomaly_detection.py`)**
   - Combines univariate **IQR** bounds with multivariate **Isolation Forest**.
   - Classifies anomalies into **Database Errors**, **Premium Products**, **Unusually Popular Products**, **Suspicious Discounts**, and **Commercial Opportunities** (hidden gems).

6. **Predictive Rating Analysis (`src/task6_predictive_modeling.py`)**
   - Trains **Linear Regression**, **Ridge Regression**, **Random Forest**, and **Gradient Boosting** models.
   - Evaluates with **MAE**, **RMSE**, **R²**, and **5-Fold Cross-Validation**, alongside **Feature Importance** and **Residual Error Analysis**.

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the full pipeline:**
   ```bash
   python main.py
   ```
   *(Optional: pass your own Kaggle Amazon Sales CSV via `python main.py --data path/to/amazon.csv`)*

3. **Run automated tests:**
   ```bash
   pytest -v
   ```

4. **Explore the interactive notebook:**
   Open `notebooks/ecommerce_analysis_complete.ipynb` in Jupyter or VS Code.
