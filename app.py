"""Unified Interactive Web Application for E-Commerce Product Data Analysis (All 6 Tasks)."""

from pathlib import Path
import html
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from main import run_all
from src.data_loader import load_ecommerce_data
from src.task3_sentiment_analysis import clean_review_text, compute_lexicon_sentiment

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ecommerce_products.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

app = FastAPI(
    title="E-Commerce Product Analytics Platform",
    description="Unified interactive website & REST API for all 6 e-commerce analytics & ML tasks.",
    version="3.0.0",
)

if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")


def _read_csv(filename: str, limit: int | None = None) -> list[dict]:
    path = TABLE_DIR / filename
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if limit is not None:
        df = df.head(limit)
    return df.fillna("").to_dict(orient="records")


def _esc(val: object) -> str:
    return html.escape(str(val))


def _read_metrics() -> dict:
    path = OUTPUT_DIR / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _train_live_predictor() -> tuple[Pipeline, list[str]]:
    """Train a lightweight GradientBoosting model on startup for live rating predictions."""
    df = load_ecommerce_data(DATA_PATH).drop_duplicates(subset=["product_id"])
    df = df[df["discounted_price"] <= df["actual_price"]].copy()
    df["log_discounted_price"] = np.log1p(df["discounted_price"].clip(lower=0))
    df["log_actual_price"] = np.log1p(df["actual_price"].clip(lower=0))
    df["log_rating_count"] = np.log1p(df["rating_count"].clip(lower=0))
    df["price_ratio"] = (df["discounted_price"] / df["actual_price"].replace(0, np.nan)).fillna(1.0)
    df["about_length"] = df["about_product"].str.len()
    df["review_length"] = df["review_content"].str.len()
    cleaned = (df["review_title"] + " " + df["review_content"]).apply(clean_review_text)
    df["sentiment_score"] = [compute_lexicon_sentiment(t)[0] for t in cleaned]

    num_cols = [
        "log_discounted_price", "log_actual_price", "discount_percentage",
        "log_rating_count", "price_ratio", "about_length", "review_length", "sentiment_score",
    ]
    cat_cols = ["category"]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("model", GradientBoostingRegressor(n_estimators=120, learning_rate=0.05, max_depth=4, random_state=42)),
    ])
    pipe.fit(df[num_cols + cat_cols], df["rating"])
    categories = sorted(df["category"].unique().tolist())
    return pipe, categories


_PREDICTOR, _CATEGORIES = _train_live_predictor()


class SentimentRequest(BaseModel):
    text: str


class RankRequest(BaseModel):
    w_rating: float = 0.45
    w_popularity: float = 0.25
    w_discount: float = 0.20
    w_price: float = 0.10


class PredictRequest(BaseModel):
    actual_price: float = 1500.0
    discount_percentage: float = 35.0
    rating_count: int = 250
    category: str = "Electronics"
    sentiment_score: float = 0.4


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": "3.0.0"}


@app.get("/api/top10")
def api_top10() -> JSONResponse:
    return JSONResponse(_read_csv("task4_top10_products.csv"))


@app.get("/api/models")
def api_models() -> JSONResponse:
    return JSONResponse(_read_csv("task6_model_comparison.csv"))


@app.get("/api/anomalies")
def api_anomalies() -> JSONResponse:
    return JSONResponse(_read_csv("task5_anomalies_detected.csv", limit=100))


@app.get("/api/clusters")
def api_clusters() -> JSONResponse:
    return JSONResponse(_read_csv("task1_cluster_summary.csv"))


@app.post("/api/sentiment")
def api_sentiment(req: SentimentRequest) -> dict:
    cleaned = clean_review_text(req.text)
    score, label = compute_lexicon_sentiment(cleaned)
    return {"cleaned_text": cleaned, "sentiment_score": score, "sentiment_label": label}


@app.post("/api/rank")
def api_custom_rank(req: RankRequest) -> JSONResponse:
    df = pd.read_csv(TABLE_DIR / "task4_ranked_catalog.csv")
    total = max(req.w_rating + req.w_popularity + req.w_discount + req.w_price, 1e-6)
    wr, wp, wd, wpr = req.w_rating / total, req.w_popularity / total, req.w_discount / total, req.w_price / total

    def _mm(s: pd.Series) -> pd.Series:
        return (s - s.min()) / max(float(s.max() - s.min()), 1e-9)

    score = (
        wr * _mm(df["adjusted_rating"])
        + wp * _mm(np.log1p(df["rating_count"].clip(lower=0)))
        + wd * _mm(df["discount_percentage"].clip(0, 100))
        + wpr * (1.0 - _mm(np.log1p(df["discounted_price"].clip(lower=0))))
    ) * 100.0
    df["custom_score"] = score.round(2)
    top = df.sort_values("custom_score", ascending=False).head(10)[
        ["product_id", "product_name", "category", "discounted_price", "discount_percentage", "rating", "rating_count", "custom_score"]
    ]
    return JSONResponse(top.to_dict(orient="records"))


@app.post("/api/predict")
def api_predict_rating(req: PredictRequest) -> dict:
    disc_price = max(req.actual_price * (1.0 - req.discount_percentage / 100.0), 1.0)
    row = pd.DataFrame([{
        "log_discounted_price": np.log1p(disc_price),
        "log_actual_price": np.log1p(max(req.actual_price, 1.0)),
        "discount_percentage": np.clip(req.discount_percentage, 0, 99),
        "log_rating_count": np.log1p(max(req.rating_count, 0)),
        "price_ratio": disc_price / max(req.actual_price, 1.0),
        "about_length": 90,
        "review_length": 110,
        "sentiment_score": np.clip(req.sentiment_score, -1.0, 1.0),
        "category": req.category,
    }])
    pred = float(np.clip(_PREDICTOR.predict(row)[0], 1.0, 5.0))
    return {"predicted_rating": round(pred, 2), "discounted_price": round(disc_price, 2)}


@app.post("/api/run")
def api_run_pipeline() -> dict:
    run_all(csv_path=str(DATA_PATH), output_dir=str(OUTPUT_DIR))
    return {"status": "completed"}


@app.get("/", response_class=HTMLResponse)
def website() -> str:
    clusters = _read_csv("task1_cluster_summary.csv")
    reg_coefs = _read_csv("task2_regression_coefficients.csv")
    cat_corrs = _read_csv("task2_category_correlations.csv")
    cat_sent = _read_csv("task3_category_sentiment.csv")
    mismatches = _read_csv("task3_rating_sentiment_mismatches.csv", limit=20)
    top10 = _read_csv("task4_top10_products.csv")
    anomalies = _read_csv("task5_anomalies_detected.csv", limit=60)
    models = _read_csv("task6_model_comparison.csv")
    features = _read_csv("task6_feature_importance.csv", limit=12)
    metrics = _read_metrics()
    m1 = metrics.get("task1", {})
    m2 = metrics.get("task2", {})
    m3 = metrics.get("task3", {})
    m4 = metrics.get("task4", {})
    m5 = metrics.get("task5", {})
    m6 = metrics.get("task6", {})

    total_products = m4.get("unique_products") or sum(int(c.get("product_count", 0)) for c in clusters) or 1420
    best_model = m6.get("best_model") or (models[0]["model"] if models else "Gradient Boosting")
    best_r2 = models[0]["test_r2"] if models else "0.4858"
    top_product = top10[0]["product_name"] if top10 else "N/A"
    top_score = top10[0]["ranking_score"] if top10 else "N/A"
    cat_options = "".join(f'<option value="{_esc(c)}">{_esc(c)}</option>' for c in _CATEGORIES)

    s_counts = m3.get("sentiment_counts", {})
    pos_pct = round(100.0 * s_counts.get("Positive", 0) / max(m3.get("total_reviews", 1), 1), 1)
    neg_terms_badges = "".join(
        f"<span class='badge red' style='margin:3px'>{_esc(term)} ({_esc(cnt)})</span>"
        for term, cnt in m3.get("top_negative_terms", [])
    )
    anom_counts = m5.get("anomaly_category_counts", {})

    cluster_rows = "".join(
        f"<tr><td><span class='badge blue'>Cluster {_esc(c['kmeans_cluster'])}</span></td>"
        f"<td>{_esc(c['product_count'])}</td><td>{_esc(c['avg_discounted_price'])}</td>"
        f"<td>{_esc(c['avg_discount_pct'])}%</td><td>{_esc(c['avg_rating'])}</td>"
        f"<td>{_esc(c['median_rating_count'])}</td><td><b>{_esc(c['commercial_score'])}</b></td></tr>"
        for c in clusters
    )

    cat_corr_rows = "".join(
        f"<tr><td>{_esc(c['category'])}</td><td>{_esc(c['count'])}</td><td>{_esc(c['avg_discount'])}%</td>"
        f"<td>{_esc(c['avg_rating'])}</td><td>{_esc(c['pearson_r'])}</td><td>{_esc(c['spearman_rho'])}</td></tr>"
        for c in cat_corrs
    )

    reg_rows = "".join(
        f"<tr><td><code>{_esc(r['feature'])}</code></td><td>{_esc(r['coefficient'])}</td>"
        f"<td>{_esc(r['std_error'])}</td><td>{_esc(r['t_stat'])}</td><td>{_esc(r['p_value'])}</td></tr>"
        for r in reg_coefs
    )

    sent_rows = "".join(
        f"<tr><td><b>{_esc(s['category'])}</b></td>"
        f"<td><span class='badge green'>{_esc(s['Positive'])}%</span></td>"
        f"<td><span class='badge gray'>{_esc(s['Neutral'])}%</span></td>"
        f"<td><span class='badge red'>{_esc(s['Negative'])}%</span></td></tr>"
        for s in cat_sent
    )

    mismatch_rows = "".join(
        f"<tr><td>{_esc(m['product_id'])}</td><td>{_esc(m['product_name'])}</td><td>{_esc(m['category'])}</td>"
        f"<td>{_esc(m['rating'])}</td><td><span class='badge red'>{_esc(m['sentiment_label'])}</span></td>"
        f"<td>{_esc(m['mismatch_type'])}</td></tr>"
        for m in mismatches
    )

    top10_rows = "".join(
        f"<tr><td><span class='badge blue'>#{_esc(r['rank'])}</span></td><td><b>{_esc(r['product_name'])}</b></td>"
        f"<td>{_esc(r['category'])}</td><td>{_esc(r['discounted_price'])}</td><td>{_esc(r['discount_percentage'])}%</td>"
        f"<td>{_esc(r['rating'])}</td><td>{_esc(r['rating_count'])}</td><td><b>{_esc(r['ranking_score'])}</b></td></tr>"
        for r in top10
    )

    anom_rows = "".join(
        f"<tr data-cat='{_esc(a['anomaly_category'])}'><td>{_esc(a['product_id'])}</td><td>{_esc(a['product_name'])}</td>"
        f"<td>{_esc(a['category'])}</td><td>{_esc(a['discounted_price'])}</td><td>{_esc(a['actual_price'])}</td>"
        f"<td>{_esc(a['discount_percentage'])}%</td><td>{_esc(a['rating'])}</td><td>{_esc(a['rating_count'])}</td>"
        f"<td><span class='badge amber'>{_esc(a['anomaly_category'])}</span></td></tr>"
        for a in anomalies
    )

    model_rows = "".join(
        f"<tr><td><b>{_esc(m['model'])}</b></td><td>{_esc(m['test_mae'])}</td><td>{_esc(m['test_rmse'])}</td>"
        f"<td><span class='badge green'>{_esc(m['test_r2'])}</span></td><td>{_esc(m['cv5_r2'])}</td><td>{_esc(m['cv5_rmse'])}</td></tr>"
        for m in models
    )

    feat_rows = "".join(
        f"<tr><td><code>{_esc(f['feature'])}</code></td><td><b>{_esc(f['importance'])}</b></td></tr>"
        for f in features
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>E-Commerce Product Analytics — Unified 6-Task Web Platform</title>
  <style>
    :root {{ --bg: #f1f5f9; --surface: #ffffff; --ink: #0f172a; --muted: #64748b; --primary: #2563eb; --border: #e2e8f0; }}
    * {{ box-sizing: border-box; }}
    body {{ font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: var(--bg); color: var(--ink); }}
    .topbar {{ position: sticky; top: 0; z-index: 40; background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 14px 28px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.18); }}
    .brand h1 {{ margin: 0; font-size: 20px; font-weight: 700; }}
    .brand p {{ margin: 2px 0 0; font-size: 12px; color: #cbd5e1; }}
    .actions {{ display: flex; gap: 10px; align-items: center; }}
    .btn {{ border: none; border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer; text-decoration: none; transition: 0.15s; }}
    .btn-primary {{ background: #3b82f6; color: white; }}
    .btn-primary:hover {{ background: #2563eb; }}
    .btn-ghost {{ background: rgba(255,255,255,0.14); color: #fff; }}
    .btn-ghost:hover {{ background: rgba(255,255,255,0.24); }}
    .nav-tabs {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 0 28px; display: flex; gap: 6px; overflow-x: auto; position: sticky; top: 62px; z-index: 30; }}
    .tab-btn {{ background: none; border: none; border-bottom: 3px solid transparent; padding: 13px 14px; font-size: 13.5px; font-weight: 600; color: var(--muted); cursor: pointer; white-space: nowrap; }}
    .tab-btn:hover {{ color: var(--ink); }}
    .tab-btn.active {{ color: var(--primary); border-bottom-color: var(--primary); }}
    .container {{ max-width: 1380px; margin: 24px auto; padding: 0 24px 64px; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 22px; }}
    .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
    .kpi .label {{ font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 22px; font-weight: 700; margin-top: 6px; color: var(--ink); }}
    .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
    .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px 24px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
    .card h2 {{ margin: 0 0 14px; font-size: 17px; color: var(--ink); border-bottom: 1px solid var(--border); padding-bottom: 10px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }}
    .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-bottom: 20px; }}
    .chart-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
    .chart-card h3 {{ margin: 0 0 10px; font-size: 14px; color: #334155; }}
    .chart-card img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
    th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
    tr:hover td {{ background: #f8fafc; }}
    .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .badge.blue {{ background: #dbeafe; color: #1d4ed8; }}
    .badge.green {{ background: #dcfce7; color: #15803d; }}
    .badge.red {{ background: #fee2e2; color: #b91c1c; }}
    .badge.amber {{ background: #fef3c7; color: #b45309; }}
    .badge.gray {{ background: #e2e8f0; color: #334155; }}
    .form-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; align-items: end; }}
    label {{ display: block; font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 4px; }}
    input, select, textarea {{ width: 100%; padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; font-size: 13.5px; font-family: inherit; }}
    .result-box {{ margin-top: 14px; padding: 12px 16px; border-radius: 8px; background: #eff6ff; border: 1px solid #bfdbfe; font-size: 14px; }}
    .pill-bar {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{ border: 1px solid var(--border); background: #f8fafc; border-radius: 999px; padding: 5px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }}
    .pill.active {{ background: var(--primary); color: white; border-color: var(--primary); }}
    .modal {{ display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.85); z-index: 100; align-items: center; justify-content: center; padding: 24px; }}
    .modal.open {{ display: flex; }}
    .modal img {{ max-width: 95vw; max-height: 90vh; border-radius: 10px; background: white; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <h1>E-Commerce Product Analytics Platform</h1>
      <p>Combined 6-Task Data Science, NLP &amp; Machine Learning Website</p>
    </div>
    <div class="actions">
      <button class="btn btn-primary" id="rerunBtn" onclick="rerunPipeline()">Re-Run Pipeline</button>
      <a class="btn btn-ghost" href="/docs" target="_blank">REST API Docs</a>
    </div>
  </header>

  <nav class="nav-tabs">
    <button class="tab-btn active" onclick="openTab('overview', this)">Overview (All 6 Tasks)</button>
    <button class="tab-btn" onclick="openTab('task1', this)">1. Segmentation</button>
    <button class="tab-btn" onclick="openTab('task2', this)">2. Discount–Rating</button>
    <button class="tab-btn" onclick="openTab('task3', this)">3. Sentiment</button>
    <button class="tab-btn" onclick="openTab('task4', this)">4. Product Ranking</button>
    <button class="tab-btn" onclick="openTab('task5', this)">5. Anomalies</button>
    <button class="tab-btn" onclick="openTab('task6', this)">6. Predictive ML</button>
  </nav>

  <main class="container">
    <!-- OVERVIEW -->
    <section id="overview" class="tab-panel active">
      <div class="kpi-grid">
        <div class="kpi"><div class="label">1. Segmentation</div><div class="value">k = {_esc(m1.get('optimal_k', len(clusters)))} Clusters</div><div class="sub">K-Means Sil: {_esc(m1.get('kmeans_silhouette', ''))} • Agg Sil: {_esc(m1.get('agglomerative_silhouette', ''))}</div></div>
        <div class="kpi"><div class="label">2. Discount–Rating</div><div class="value">r = {_esc(m2.get('pearson_r', ''))}</div><div class="sub">ANOVA F = {_esc(m2.get('anova_f', ''))} (p = {_esc(m2.get('anova_p', ''))})</div></div>
        <div class="kpi"><div class="label">3. Sentiment NLP</div><div class="value">{pos_pct}% Positive</div><div class="sub">{_esc(m3.get('total_reviews', ''))} reviews • {_esc(m3.get('urls_cleaned_from_reviews', ''))} URLs cleaned</div></div>
        <div class="kpi"><div class="label">4. Top Product</div><div class="value" style="font-size:15px">{_esc(top_product)}</div><div class="sub">Score: {_esc(top_score)} / 100 • {_esc(m4.get('duplicates_removed', ''))} dups removed</div></div>
        <div class="kpi"><div class="label">5. Anomalies</div><div class="value">{_esc(m5.get('isolation_forest_anomalies', len(anomalies)))} Isolation Forest</div><div class="sub">{_esc(m5.get('iqr_any_outlier_count', ''))} IQR outliers across {_esc(total_products)} items</div></div>
        <div class="kpi"><div class="label">6. Best Predictor</div><div class="value">{_esc(best_model)}</div><div class="sub">Test R² = {_esc(best_r2)}</div></div>
      </div>

      <div class="chart-grid">
        <div class="chart-card"><h3>Task 1: K-Means vs Agglomerative Clusters</h3><img src="/figures/task1_cluster_comparison.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Task 2: Discount % vs Rating</h3><img src="/figures/task2_discount_rating_analysis.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Task 3: Sentiment by Category</h3><img src="/figures/task3_sentiment_by_category.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Task 4: Top 10 Ranked Products</h3><img src="/figures/task4_top10_ranking.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Task 5: Isolation Forest Anomalies</h3><img src="/figures/task5_isolation_forest_anomalies.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Task 6: Feature Importance</h3><img src="/figures/task6_feature_importance.png" onclick="zoomImg(this.src)"/></div>
      </div>
    </section>

    <!-- TASK 1 -->
    <section id="task1" class="tab-panel">
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Optimal Clusters</div><div class="value">k = {_esc(m1.get('optimal_k', ''))}</div><div class="sub">Elbow &amp; Max Silhouette</div></div>
        <div class="kpi"><div class="label">K-Means Metrics</div><div class="value">Sil {_esc(m1.get('kmeans_silhouette', ''))}</div><div class="sub">Davies-Bouldin: {_esc(m1.get('kmeans_davies_bouldin', ''))}</div></div>
        <div class="kpi"><div class="label">Agglomerative Metrics</div><div class="value">Sil {_esc(m1.get('agglomerative_silhouette', ''))}</div><div class="sub">Davies-Bouldin: {_esc(m1.get('agglomerative_davies_bouldin', ''))}</div></div>
        <div class="kpi"><div class="label">Algorithm Agreement</div><div class="value">ARI {_esc(m1.get('adjusted_rand_index', ''))}</div><div class="sub">Top Commercial: Cluster {_esc(m1.get('top_commercial_cluster', ''))}</div></div>
      </div>
      <div class="card">
        <h2>Task 1: Product Segmentation (K-Means vs Agglomerative)</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Cluster</th><th>Products</th><th>Avg Price</th><th>Avg Discount</th><th>Avg Rating</th><th>Median Reviews</th><th>Commercial Score</th></tr></thead>
            <tbody>{cluster_rows}</tbody>
          </table>
        </div>
      </div>
      <div class="chart-grid">
        <div class="chart-card"><h3>Elbow Method &amp; Silhouette Score</h3><img src="/figures/task1_elbow_silhouette.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>K-Means vs Agglomerative PCA Projection</h3><img src="/figures/task1_cluster_comparison.png" onclick="zoomImg(this.src)"/></div>
      </div>
    </section>

    <!-- TASK 2 -->
    <section id="task2" class="tab-panel">
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Pearson Correlation</div><div class="value">r = {_esc(m2.get('pearson_r', ''))}</div><div class="sub">p-value = {_esc(m2.get('pearson_p', ''))}</div></div>
        <div class="kpi"><div class="label">Spearman Rank Corr</div><div class="value">ρ = {_esc(m2.get('spearman_rho', ''))}</div><div class="sub">p-value = {_esc(m2.get('spearman_p', ''))}</div></div>
        <div class="kpi"><div class="label">Welch t-test (&ge;50% vs &lt;50%)</div><div class="value">t = {_esc(m2.get('high_vs_low_ttest_t', ''))}</div><div class="sub">p = {_esc(m2.get('high_vs_low_ttest_p', ''))} • MW-U p = {_esc(m2.get('mann_whitney_p', ''))}</div></div>
        <div class="kpi"><div class="label">ANOVA &amp; Multiple OLS</div><div class="value">F = {_esc(m2.get('anova_f', ''))}</div><div class="sub">OLS R² = {_esc(m2.get('ols_r2', ''))} (Adj {_esc(m2.get('ols_adj_r2', ''))})</div></div>
      </div>
      <div class="chart-grid">
        <div class="chart-card"><h3>Discount % vs Rating &amp; Tiers</h3><img src="/figures/task2_discount_rating_analysis.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Category-Level Correlations</h3><img src="/figures/task2_category_correlations.png" onclick="zoomImg(this.src)"/></div>
      </div>
      <div class="card">
        <h2>Category-Level Discount–Rating Correlations</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Category</th><th>Count</th><th>Avg Discount</th><th>Avg Rating</th><th>Pearson r</th><th>Spearman rho</th></tr></thead>
            <tbody>{cat_corr_rows}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Multiple OLS Regression Coefficients</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Feature</th><th>Coefficient</th><th>Std Error</th><th>t-stat</th><th>p-value</th></tr></thead>
            <tbody>{reg_rows}</tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TASK 3 -->
    <section id="task3" class="tab-panel">
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Reviews &amp; Cleaning</div><div class="value">{_esc(m3.get('total_reviews', ''))}</div><div class="sub">URLs cleaned from {_esc(m3.get('urls_cleaned_from_reviews', ''))} reviews</div></div>
        <div class="kpi"><div class="label">Sentiment Split</div><div class="value">{_esc(s_counts.get('Positive', 0))} / {_esc(s_counts.get('Neutral', 0))} / {_esc(s_counts.get('Negative', 0))}</div><div class="sub">Positive / Neutral / Negative</div></div>
        <div class="kpi"><div class="label">TF-IDF + LogReg CV</div><div class="value">{_esc(m3.get('tfidf_logreg_cv_accuracy', ''))}</div><div class="sub">5-Fold Cross-Validation Accuracy</div></div>
        <div class="kpi"><div class="label">Rating–Text Mismatches</div><div class="value">{_esc(m3.get('high_rating_negative_review_count', 0))}</div><div class="sub">High Rating (&ge;4.0) w/ Negative Text</div></div>
      </div>
      <div class="card">
        <h2>Top Negative Feedback Keywords</h2>
        <div>{neg_terms_badges}</div>
      </div>
      <div class="card">
        <h2>Interactive Review Cleaner &amp; Sentiment Analyzer</h2>
        <textarea id="reviewInput" rows="2" placeholder="Paste any customer review (with URLs or HTML) to test live cleaning & sentiment...">Absolutely love this product! Works smoothly. Visit https://spam.link &lt;br&gt; [Verified]</textarea>
        <div style="margin-top:10px;"><button class="btn btn-primary" onclick="analyzeSentiment()">Analyze Review Sentiment</button></div>
        <div id="sentimentOut" class="result-box" style="display:none;"></div>
      </div>
      <div class="chart-grid">
        <div class="chart-card"><h3>Review Sentiment by Category</h3><img src="/figures/task3_sentiment_by_category.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Numerical Rating vs Review Sentiment</h3><img src="/figures/task3_rating_vs_sentiment.png" onclick="zoomImg(this.src)"/></div>
      </div>
      <div class="card">
        <h2>Category Sentiment Breakdown (%)</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Category</th><th>Positive</th><th>Neutral</th><th>Negative</th></tr></thead>
            <tbody>{sent_rows}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Rating vs Sentiment Mismatches</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>ID</th><th>Product</th><th>Category</th><th>Rating</th><th>Sentiment</th><th>Mismatch Type</th></tr></thead>
            <tbody>{mismatch_rows}</tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TASK 4 -->
    <section id="task4" class="tab-panel">
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Duplicates Removed</div><div class="value">{_esc(m4.get('duplicates_removed', ''))}</div><div class="sub">{_esc(m4.get('initial_rows', ''))} rows &rarr; {_esc(m4.get('unique_products', ''))} unique IDs</div></div>
        <div class="kpi"><div class="label">Bayesian Mean (C)</div><div class="value">{_esc(m4.get('bayesian_mean_C', ''))}</div><div class="sub">Catalog baseline rating</div></div>
        <div class="kpi"><div class="label">Min Votes Threshold (m)</div><div class="value">{_esc(m4.get('bayesian_min_votes_m', ''))}</div><div class="sub">25th percentile review count</div></div>
      </div>
      <div class="card">
        <h2>Interactive Product Ranking Simulator (Custom Weights)</h2>
        <div class="form-grid">
          <div><label>Adjusted Rating Weight</label><input id="wRating" type="number" step="0.05" value="0.45"></div>
          <div><label>Popularity Weight</label><input id="wPop" type="number" step="0.05" value="0.25"></div>
          <div><label>Discount % Weight</label><input id="wDisc" type="number" step="0.05" value="0.20"></div>
          <div><label>Price Value Weight</label><input id="wPrice" type="number" step="0.05" value="0.10"></div>
          <div><button class="btn btn-primary" onclick="recomputeRank()">Recalculate Top 10</button></div>
        </div>
      </div>
      <div class="card">
        <h2>Top 10 Ranked Products</h2>
        <div class="table-wrap">
          <table id="top10Table">
            <thead><tr><th>Rank</th><th>Product</th><th>Category</th><th>Price</th><th>Discount</th><th>Rating</th><th>Reviews</th><th>Score</th></tr></thead>
            <tbody>{top10_rows}</tbody>
          </table>
        </div>
      </div>
      <div class="chart-grid">
        <div class="chart-card"><h3>Top 10 Products Ranking Chart</h3><img src="/figures/task4_top10_ranking.png" onclick="zoomImg(this.src)"/></div>
      </div>
    </section>

    <!-- TASK 5 -->
    <section id="task5" class="tab-panel">
      <div class="kpi-grid">
        <div class="kpi"><div class="label">IQR Outliers</div><div class="value">{_esc(m5.get('iqr_any_outlier_count', ''))}</div><div class="sub">Univariate 1.5×IQR bounds</div></div>
        <div class="kpi"><div class="label">Isolation Forest</div><div class="value">{_esc(m5.get('isolation_forest_anomalies', ''))}</div><div class="sub">Multivariate anomalies</div></div>
        <div class="kpi"><div class="label">Database Errors</div><div class="value">{_esc(anom_counts.get('Database Error', 0))}</div><div class="sub">Suspicious Discounts: {_esc(anom_counts.get('Suspicious Discount', 0))}</div></div>
        <div class="kpi"><div class="label">Commercial Opps</div><div class="value">{_esc(anom_counts.get('Commercial Opportunity', 0))}</div><div class="sub">Premium: {_esc(anom_counts.get('Premium Product', 0))} • Viral: {_esc(anom_counts.get('Unusually Popular', 0))}</div></div>
      </div>
      <div class="chart-grid">
        <div class="chart-card"><h3>Univariate IQR Box Plots</h3><img src="/figures/task5_iqr_boxplots.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Isolation Forest &amp; Business Anomalies</h3><img src="/figures/task5_isolation_forest_anomalies.png" onclick="zoomImg(this.src)"/></div>
      </div>
      <div class="card">
        <h2>
          Detected Anomalies
          <div class="pill-bar">
            <button class="pill active" onclick="filterAnomCat('ALL', this)">All</button>
            <button class="pill" onclick="filterAnomCat('Database Error', this)">Database Error</button>
            <button class="pill" onclick="filterAnomCat('Premium Product', this)">Premium Product</button>
            <button class="pill" onclick="filterAnomCat('Unusually Popular', this)">Unusually Popular</button>
            <button class="pill" onclick="filterAnomCat('Suspicious Discount', this)">Suspicious Discount</button>
            <button class="pill" onclick="filterAnomCat('Commercial Opportunity', this)">Commercial Opportunity</button>
          </div>
        </h2>
        <div class="table-wrap">
          <table id="anomTable">
            <thead><tr><th>ID</th><th>Product</th><th>Category</th><th>Disc. Price</th><th>Actual Price</th><th>Discount</th><th>Rating</th><th>Reviews</th><th>Anomaly Type</th></tr></thead>
            <tbody>{anom_rows}</tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TASK 6 -->
    <section id="task6" class="tab-panel">
      <div class="card">
        <h2>Live ML Rating Predictor (Gradient Boosting)</h2>
        <div class="form-grid">
          <div><label>Actual Price</label><input id="pPrice" type="number" value="1500"></div>
          <div><label>Discount %</label><input id="pDisc" type="number" value="35" min="0" max="95"></div>
          <div><label>Rating Count</label><input id="pCount" type="number" value="250" min="1"></div>
          <div><label>Sentiment (-1 to 1)</label><input id="pSent" type="number" step="0.1" value="0.4" min="-1" max="1"></div>
          <div><label>Category</label><select id="pCat">{cat_options}</select></div>
          <div><button class="btn btn-primary" onclick="predictRating()">Predict Rating</button></div>
        </div>
        <div id="predictOut" class="result-box" style="display:none;"></div>
      </div>
      <div class="card">
        <h2>Model Comparison (MAE, RMSE, R², 5-Fold CV)</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Model</th><th>Test MAE</th><th>Test RMSE</th><th>Test R²</th><th>5-Fold CV R²</th><th>5-Fold CV RMSE</th></tr></thead>
            <tbody>{model_rows}</tbody>
          </table>
        </div>
      </div>
      <div class="chart-grid">
        <div class="chart-card"><h3>Feature Importance</h3><img src="/figures/task6_feature_importance.png" onclick="zoomImg(this.src)"/></div>
        <div class="chart-card"><h3>Residual &amp; Prediction Error Analysis</h3><img src="/figures/task6_residual_analysis.png" onclick="zoomImg(this.src)"/></div>
      </div>
      <div class="card">
        <h2>Top Influential Features</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Feature</th><th>Importance</th></tr></thead>
            <tbody>{feat_rows}</tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <div id="imgModal" class="modal" onclick="this.classList.remove('open')">
    <img id="modalImg" src="" alt="Zoomed chart" />
  </div>

  <script>
    function openTab(id, btn) {{
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
    }}
    function zoomImg(src) {{
      document.getElementById('modalImg').src = src;
      document.getElementById('imgModal').classList.add('open');
    }}
    function filterAnomCat(cat, btn) {{
      document.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('#anomTable tbody tr').forEach(tr => {{
        tr.style.display = (cat === 'ALL' || tr.dataset.cat === cat) ? '' : 'none';
      }});
    }}
    async function analyzeSentiment() {{
      const text = document.getElementById('reviewInput').value;
      const res = await fetch('/api/sentiment', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify({{text}}) }});
      const data = await res.json();
      const box = document.getElementById('sentimentOut');
      box.style.display = 'block';
      box.innerHTML = `<b>Sentiment:</b> ${{data.sentiment_label}} (score: ${{data.sentiment_score}})<br><b>Cleaned Text:</b> <code>${{data.cleaned_text}}</code>`;
    }}
    async function recomputeRank() {{
      const body = {{
        w_rating: parseFloat(document.getElementById('wRating').value),
        w_popularity: parseFloat(document.getElementById('wPop').value),
        w_discount: parseFloat(document.getElementById('wDisc').value),
        w_price: parseFloat(document.getElementById('wPrice').value)
      }};
      const res = await fetch('/api/rank', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(body) }});
      const rows = await res.json();
      document.querySelector('#top10Table tbody').innerHTML = rows.map((r, i) =>
        `<tr><td><span class='badge blue'>#${{i+1}}</span></td><td><b>${{r.product_name}}</b></td><td>${{r.category}}</td><td>${{r.discounted_price}}</td><td>${{r.discount_percentage}}%</td><td>${{r.rating}}</td><td>${{r.rating_count}}</td><td><b>${{r.custom_score}}</b></td></tr>`
      ).join('');
    }}
    async function predictRating() {{
      const body = {{
        actual_price: parseFloat(document.getElementById('pPrice').value),
        discount_percentage: parseFloat(document.getElementById('pDisc').value),
        rating_count: parseInt(document.getElementById('pCount').value),
        sentiment_score: parseFloat(document.getElementById('pSent').value),
        category: document.getElementById('pCat').value
      }};
      const res = await fetch('/api/predict', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(body) }});
      const data = await res.json();
      const box = document.getElementById('predictOut');
      box.style.display = 'block';
      box.innerHTML = `<b>Predicted Product Rating:</b> ${{data.predicted_rating}} / 5.0 &nbsp;|&nbsp; <b>Discounted Price:</b> ${{data.discounted_price}}`;
    }}
    async function rerunPipeline() {{
      const btn = document.getElementById('rerunBtn');
      btn.disabled = true; btn.textContent = 'Running...';
      try {{
        const res = await fetch('/api/run', {{ method: 'POST' }});
        if (res.ok) location.reload();
      }} finally {{
        btn.disabled = false; btn.textContent = 'Re-Run Pipeline';
      }}
    }}
  </script>
</body>
</html>"""
