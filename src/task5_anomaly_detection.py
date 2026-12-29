"""Task 5: Anomaly and Outlier Detection using IQR and Isolation Forest."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def run_anomaly_detection(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs",
    contamination: float = 0.04,
    random_state: int = 42,
) -> dict:
    """Detect outliers via IQR and Isolation Forest, and categorize business anomalies."""
    out = Path(output_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    work_df = df.drop_duplicates(subset=["product_id"]).copy().reset_index(drop=True)
    work_df["price_ratio"] = work_df["discounted_price"] / work_df["actual_price"].replace(0, np.nan)
    work_df["price_ratio"] = work_df["price_ratio"].fillna(1.0)

    # 1. Univariate IQR outlier detection
    iqr_cols = ["discounted_price", "actual_price", "discount_percentage", "rating", "rating_count"]
    iqr_summary = {}
    iqr_flags = pd.DataFrame(index=work_df.index)
    for col in iqr_cols:
        low, high = _iqr_bounds(work_df[col])
        flag = (work_df[col] < low) | (work_df[col] > high)
        iqr_flags[f"iqr_{col}"] = flag
        iqr_summary[col] = {"lower": round(low, 2), "upper": round(high, 2), "outlier_count": int(flag.sum())}

    work_df["iqr_any_outlier"] = iqr_flags.any(axis=1)

    # 2. Multivariate Isolation Forest
    iso_features = pd.DataFrame({
        "discounted_price": work_df["discounted_price"],
        "actual_price": work_df["actual_price"],
        "discount_percentage": work_df["discount_percentage"],
        "rating": work_df["rating"],
        "log_rating_count": np.log1p(work_df["rating_count"].clip(lower=0)),
        "price_ratio": work_df["price_ratio"],
    })
    X_scaled = StandardScaler().fit_transform(iso_features)
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    work_df["iso_label"] = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    work_df["iso_score"] = iso.decision_function(X_scaled)
    work_df["is_iso_anomaly"] = work_df["iso_label"] == -1

    # 3. Classify business-meaningful anomaly categories
    price_upper = iqr_summary["actual_price"]["upper"]
    rc_upper = iqr_summary["rating_count"]["upper"]
    median_price = float(work_df["discounted_price"].median())

    def classify_anomaly(row: pd.Series) -> str:
        if row["discounted_price"] > row["actual_price"] or row["rating"] > 5.0 or row["rating"] < 1.0:
            return "Database Error"
        if row["discount_percentage"] >= 80 and row["rating"] <= 3.0:
            return "Suspicious Discount"
        if row["actual_price"] > max(price_upper, 25000) and row["rating"] >= 4.2:
            return "Premium Product"
        if row["rating_count"] > max(rc_upper, 50000):
            return "Unusually Popular"
        if row["rating"] >= 4.6 and row["rating_count"] <= 50 and row["discounted_price"] <= median_price * 1.5:
            return "Commercial Opportunity"
        if row["is_iso_anomaly"]:
            return "Multivariate Outlier"
        return "Normal"

    work_df["anomaly_category"] = work_df.apply(classify_anomaly, axis=1)

    anomalies_df = work_df[work_df["anomaly_category"] != "Normal"].copy()
    anomalies_df.to_csv(table_dir / "task5_anomalies_detected.csv", index=False)

    # Figure 1: Box plots for IQR visualization
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col, title in zip(
        axes.ravel(),
        ["discounted_price", "discount_percentage", "rating", "rating_count"],
        ["Discounted Price (IQR)", "Discount Percentage (IQR)", "Customer Rating (IQR)", "Rating Count (IQR)"],
    ):
        sns.boxplot(y=work_df[col], ax=ax, color="#60a5fa")
        ax.set_title(f"{title} — {iqr_summary[col]['outlier_count']} IQR outliers")
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(fig_dir / "task5_iqr_boxplots.png", dpi=150)
    plt.close(fig)

    # Figure 2: Scatter plot highlighting Anomaly Categories
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    palette = {
        "Normal": "#cbd5e1",
        "Database Error": "#dc2626",
        "Suspicious Discount": "#ea580c",
        "Premium Product": "#7c3aed",
        "Unusually Popular": "#0284c7",
        "Commercial Opportunity": "#16a34a",
        "Multivariate Outlier": "#eab308",
    }
    sns.scatterplot(
        data=work_df, x="discount_percentage", y="rating",
        hue="anomaly_category", palette=palette, alpha=0.75, s=35, ax=axes[0],
    )
    axes[0].set_title("Anomalies: Discount % vs Rating")
    axes[0].set_xlabel("Discount Percentage (%)")
    axes[0].set_ylabel("Customer Rating")
    axes[0].legend(title="Category", fontsize=8, loc="lower left")
    axes[0].grid(alpha=0.3)

    sns.scatterplot(
        data=work_df, x="discounted_price", y="rating_count",
        hue="anomaly_category", palette=palette, alpha=0.75, s=35, ax=axes[1], legend=False,
    )
    axes[1].set_yscale("log")
    axes[1].set_title("Anomalies: Discounted Price vs Log(Rating Count)")
    axes[1].set_xlabel("Discounted Price")
    axes[1].set_ylabel("Rating Count (log scale)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "task5_isolation_forest_anomalies.png", dpi=150)
    plt.close(fig)

    cat_counts = work_df["anomaly_category"].value_counts().to_dict()
    return {
        "total_unique_products": len(work_df),
        "iqr_summary": iqr_summary,
        "iqr_any_outlier_count": int(work_df["iqr_any_outlier"].sum()),
        "isolation_forest_anomalies": int(work_df["is_iso_anomaly"].sum()),
        "anomaly_category_counts": cat_counts,
        "anomalies_df": anomalies_df,
    }
