# E-Commerce Product Data Analysis — Executive Summary

## 1. Product Segmentation (K-Means vs Agglomerative)
- **Optimal Clusters (k):** 2
- **K-Means Silhouette:** 0.1955 (Davies-Bouldin: 1.8167)
- **Agglomerative Silhouette:** 0.2027 (Davies-Bouldin: 1.905)
- **Cluster Agreement (ARI):** 0.2202
- **Top Commercial Potential Cluster:** Cluster 1

## 2. Discount–Rating Relationship
- **Pearson r:** -0.122 (p = 0.0)
- **Spearman rho:** -0.0226 (p = 0.39526)
- **High (>=50%) vs Low (<50%) Discount Welch t-test:** t = -2.286 (p = 0.02273)
- **ANOVA across Discount Tiers:** F = 8.235 (p = 2e-05)
- **Multiple OLS Regression:** R² = 0.1241, Adjusted R² = 0.1179

## 3. Review-Based Sentiment Analysis
- **Total Reviews Analyzed:** 1500 (URLs cleaned from 554 reviews)
- **Sentiment Distribution:** {'Positive': 1068, 'Neutral': 244, 'Negative': 188}
- **TF-IDF + Logistic Regression 5-Fold CV Accuracy:** 1.0
- **Rating vs Sentiment Mismatches:** 117 High-Rating/Negative-Review, 0 Low-Rating/Positive-Review

## 4. Product Ranking Model
- **Duplicate Product IDs Removed:** 80 (from 1500 rows -> 1420 unique products)
- **Bayesian Rating Parameters:** Catalog Mean C = 4.179, Min Votes Threshold m = 71.0
- **Top Ranked Product:** PrimeGear Air Fryer 4L Series-5 (Score: 81.07)

## 5. Anomaly & Outlier Detection (IQR + Isolation Forest)
- **IQR Outliers (any feature):** 288 products
- **Isolation Forest Anomalies:** 57 products
- **Business Anomaly Breakdown:** {'Normal': 1332, 'Multivariate Outlier': 31, 'Commercial Opportunity': 19, 'Premium Product': 10, 'Suspicious Discount': 10, 'Unusually Popular': 10, 'Database Error': 8}

## 6. Predictive Rating Analysis
- **Best Performing Model:** Gradient Boosting
- **Model Comparison:**

| model | test_mae | test_rmse | test_r2 | cv5_r2 | cv5_rmse |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.2043 | 0.2686 | 0.4858 | 0.5254 | 0.274 |
| Random Forest | 0.2072 | 0.273 | 0.4687 | 0.5434 | 0.2687 |
| Ridge Regression | 0.2591 | 0.334 | 0.205 | 0.2864 | 0.3383 |
| Linear Regression | 0.2599 | 0.3347 | 0.2017 | 0.2927 | 0.3364 |

---
All charts are saved in `outputs/figures/` and detailed tables in `outputs/tables/`.