"""Task 2: Discount-Rating Relationship Analysis."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def _fit_ols_with_stats(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> tuple[pd.DataFrame, dict]:
    """Fit OLS regression with exact standard errors, t-stats, p-values, R2, and Adj R2."""
    n, p = X.shape
    X_design = np.column_stack([np.ones(n), X])
    names = ["intercept"] + feature_names

    beta, *_ = np.linalg.lstsq(X_design, y, rcond=None)
    y_hat = X_design @ beta
    residuals = y - y_hat

    df_resid = n - X_design.shape[1]
    rss = float(np.sum(residuals ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (rss / tss) if tss > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid if df_resid > 0 else 0.0

    sigma2 = rss / df_resid
    cov_beta = sigma2 * np.linalg.pinv(X_design.T @ X_design)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-18))
    t_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=df_resid))

    coef_df = pd.DataFrame({
        "feature": names,
        "coefficient": np.round(beta, 5),
        "std_error": np.round(se, 5),
        "t_stat": np.round(t_vals, 3),
        "p_value": np.round(p_vals, 5),
    })
    metrics = {"r2": round(r2, 4), "adj_r2": round(adj_r2, 4), "n_obs": n, "df_resid": df_resid}
    return coef_df, metrics


def run_discount_rating_analysis(df: pd.DataFrame, output_dir: str | Path = "outputs") -> dict:
    """Analyze discount vs rating via correlations, hypothesis tests, and OLS regression."""
    out = Path(output_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    work_df = df.drop_duplicates(subset=["product_id"]).copy().reset_index(drop=True)

    # 1. Pearson and Spearman correlations
    pearson_r, pearson_p = stats.pearsonr(work_df["discount_percentage"], work_df["rating"])
    spearman_rho, spearman_p = stats.spearmanr(work_df["discount_percentage"], work_df["rating"])

    # 2. Hypothesis testing: High Discount (>=50%) vs Low/Moderate (<50%)
    high_disc = work_df.loc[work_df["discount_percentage"] >= 50, "rating"]
    low_disc = work_df.loc[work_df["discount_percentage"] < 50, "rating"]
    t_stat, t_pval = stats.ttest_ind(high_disc, low_disc, equal_var=False)
    u_stat, u_pval = stats.mannwhitneyu(high_disc, low_disc, alternative="two-sided")

    # 3. ANOVA across discount tiers
    work_df["discount_tier"] = pd.cut(
        work_df["discount_percentage"],
        bins=[-0.1, 20, 40, 60, 100],
        labels=["0-20%", "20-40%", "40-60%", "60%+"],
    )
    tier_groups = [g["rating"].values for _, g in work_df.groupby("discount_tier", observed=False) if len(g) > 1]
    anova_f, anova_p = stats.f_oneway(*tier_groups)
    kw_h, kw_p = stats.kruskal(*tier_groups)

    # 4. Multiple OLS Regression controlling for price, rating_count, and category
    reg_df = pd.DataFrame({
        "discount_percentage": work_df["discount_percentage"],
        "log_discounted_price": np.log1p(work_df["discounted_price"].clip(lower=0)),
        "log_rating_count": np.log1p(work_df["rating_count"].clip(lower=0)),
    })
    cat_dummies = pd.get_dummies(work_df["category"], prefix="cat", drop_first=True, dtype=float)
    X_reg = pd.concat([reg_df, cat_dummies], axis=1)
    coef_df, reg_metrics = _fit_ols_with_stats(X_reg.values, work_df["rating"].values, list(X_reg.columns))
    coef_df.to_csv(table_dir / "task2_regression_coefficients.csv", index=False)

    # 5. Category-level correlations
    cat_rows = []
    for cat, grp in work_df.groupby("category"):
        if len(grp) >= 10:
            r, p = stats.pearsonr(grp["discount_percentage"], grp["rating"])
            rho, sp_p = stats.spearmanr(grp["discount_percentage"], grp["rating"])
            cat_rows.append({
                "category": cat,
                "count": len(grp),
                "avg_discount": round(grp["discount_percentage"].mean(), 2),
                "avg_rating": round(grp["rating"].mean(), 2),
                "pearson_r": round(r, 4),
                "pearson_p": round(p, 4),
                "spearman_rho": round(rho, 4),
            })
    cat_corr_df = pd.DataFrame(cat_rows).sort_values("pearson_r").reset_index(drop=True)
    cat_corr_df.to_csv(table_dir / "task2_category_correlations.csv", index=False)

    # Figure 1: Scatter + Trend Line & Discount Tiers Boxplot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.regplot(
        data=work_df, x="discount_percentage", y="rating",
        scatter_kws={"alpha": 0.35, "s": 20, "color": "#2563eb"},
        line_kws={"color": "#dc2626", "linewidth": 2},
        ax=axes[0],
    )
    axes[0].set_title(f"Discount % vs Rating (Pearson r={pearson_r:.3f}, Spearman ρ={spearman_rho:.3f})")
    axes[0].set_xlabel("Discount Percentage (%)")
    axes[0].set_ylabel("Customer Rating")
    axes[0].grid(alpha=0.3)

    sns.boxplot(data=work_df, x="discount_tier", y="rating", hue="discount_tier", palette="Set2", legend=False, ax=axes[1])
    axes[1].set_title(f"Rating Distribution by Discount Tier (ANOVA F={anova_f:.2f}, p={anova_p:.4f})")
    axes[1].set_xlabel("Discount Tier")
    axes[1].set_ylabel("Customer Rating")
    axes[1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(fig_dir / "task2_discount_rating_analysis.png", dpi=150)
    plt.close(fig)

    # Figure 2: Category-level Pearson r bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#dc2626" if v < 0 else "#059669" for v in cat_corr_df["pearson_r"]]
    ax.barh(cat_corr_df["category"], cat_corr_df["pearson_r"], color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Discount-Rating Correlation (Pearson r) by Product Category")
    ax.set_xlabel("Pearson Correlation (r)")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(fig_dir / "task2_category_correlations.png", dpi=150)
    plt.close(fig)

    return {
        "pearson_r": round(float(pearson_r), 4),
        "pearson_p": round(float(pearson_p), 5),
        "spearman_rho": round(float(spearman_rho), 4),
        "spearman_p": round(float(spearman_p), 5),
        "high_vs_low_ttest_t": round(float(t_stat), 3),
        "high_vs_low_ttest_p": round(float(t_pval), 5),
        "mann_whitney_p": round(float(u_pval), 5),
        "anova_f": round(float(anova_f), 3),
        "anova_p": round(float(anova_p), 5),
        "kruskal_p": round(float(kw_p), 5),
        "ols_r2": reg_metrics["r2"],
        "ols_adj_r2": reg_metrics["adj_r2"],
        "regression_table": coef_df,
    }
