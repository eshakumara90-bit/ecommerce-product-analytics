"""Task 6: Predictive Rating Analysis using ML Regressors."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.task3_sentiment_analysis import clean_review_text, compute_lexicon_sentiment


def run_predictive_rating_analysis(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs",
    random_state: int = 42,
) -> dict:
    """Train and evaluate regression models to predict product ratings."""
    out = Path(output_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    work_df = df.drop_duplicates(subset=["product_id"]).copy().reset_index(drop=True)
    # Remove invalid pricing database errors for clean predictive modeling
    work_df = work_df[work_df["discounted_price"] <= work_df["actual_price"]].copy().reset_index(drop=True)

    # Feature engineering
    work_df["log_discounted_price"] = np.log1p(work_df["discounted_price"].clip(lower=0))
    work_df["log_actual_price"] = np.log1p(work_df["actual_price"].clip(lower=0))
    work_df["log_rating_count"] = np.log1p(work_df["rating_count"].clip(lower=0))
    work_df["price_ratio"] = (work_df["discounted_price"] / work_df["actual_price"].replace(0, np.nan)).fillna(1.0)
    work_df["about_length"] = work_df["about_product"].str.len()
    work_df["review_length"] = work_df["review_content"].str.len()

    if "sentiment_score" not in work_df.columns:
        cleaned = (work_df["review_title"] + " " + work_df["review_content"]).apply(clean_review_text)
        work_df["sentiment_score"] = [compute_lexicon_sentiment(t)[0] for t in cleaned]

    numeric_features = [
        "log_discounted_price",
        "log_actual_price",
        "discount_percentage",
        "log_rating_count",
        "price_ratio",
        "about_length",
        "review_length",
        "sentiment_score",
    ]
    categorical_features = ["category"]

    X = work_df[numeric_features + categorical_features]
    y = work_df["rating"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=random_state, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=180, learning_rate=0.05, max_depth=4, random_state=random_state),
    }

    results = []
    fitted_pipelines = {}
    for name, est in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        cv_r2 = float(cross_val_score(pipe, X, y, cv=5, scoring="r2").mean())
        cv_rmse = float(-cross_val_score(pipe, X, y, cv=5, scoring="neg_root_mean_squared_error").mean())

        results.append({
            "model": name,
            "test_mae": round(mae, 4),
            "test_rmse": round(rmse, 4),
            "test_r2": round(r2, 4),
            "cv5_r2": round(cv_r2, 4),
            "cv5_rmse": round(cv_rmse, 4),
        })
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values("test_r2", ascending=False).reset_index(drop=True)
    results_df.to_csv(table_dir / "task6_model_comparison.csv", index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_pipe = fitted_pipelines[best_model_name]

    # Feature importance from Random Forest (or Gradient Boosting if tree-based)
    tree_name = "Random Forest" if "Random Forest" in fitted_pipelines else best_model_name
    tree_pipe = fitted_pipelines[tree_name]
    feature_names = tree_pipe.named_steps["prep"].get_feature_names_out()
    importances = tree_pipe.named_steps["model"].feature_importances_
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["importance"] = imp_df["importance"].round(4)
    imp_df.to_csv(table_dir / "task6_feature_importance.csv", index=False)

    # Prediction error analysis for best model
    y_pred_best = best_pipe.predict(X_test)
    residuals = y_test - y_pred_best

    # Figure 1: Feature Importance
    fig, ax = plt.subplots(figsize=(10, 5.5))
    top_imp = imp_df.head(12).iloc[::-1]
    ax.barh(top_imp["feature"], top_imp["importance"], color="#2563eb")
    ax.set_title(f"Top Feature Importances for Rating Prediction ({tree_name})")
    ax.set_xlabel("Relative Importance")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(fig_dir / "task6_feature_importance.png", dpi=150)
    plt.close(fig)

    # Figure 2: Actual vs Predicted & Residuals
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, y_pred_best, alpha=0.5, s=25, color="#2563eb")
    lims = [min(y_test.min(), y_pred_best.min()), max(y_test.max(), y_pred_best.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5)
    axes[0].set_title(f"{best_model_name}: Actual vs Predicted Rating")
    axes[0].set_xlabel("Actual Rating")
    axes[0].set_ylabel("Predicted Rating")
    axes[0].grid(alpha=0.3)

    sns.histplot(residuals, bins=25, kde=True, color="#059669", ax=axes[1])
    axes[1].axvline(0, color="#dc2626", linestyle="--")
    axes[1].set_title(f"Prediction Error (Residual) Distribution (RMSE={results_df.iloc[0]['test_rmse']:.3f})")
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "task6_residual_analysis.png", dpi=150)
    plt.close(fig)

    return {
        "best_model": best_model_name,
        "model_comparison": results_df,
        "top_features": imp_df.head(5).to_dict(orient="records"),
        "residual_mean": round(float(residuals.mean()), 4),
        "residual_std": round(float(residuals.std()), 4),
    }
