"""Task 3: Review-Based Sentiment Analysis."""

from collections import Counter
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


POSITIVE_WORDS = {
    "love", "great", "excellent", "awesome", "fantastic", "amazing", "best",
    "good", "nice", "sturdy", "durable", "reliable", "sleek", "impressive",
    "happy", "worth", "recommended", "smoothly", "fast", "comfortable",
    "exceeded", "value", "perfect", "super", "clean", "bright", "solid",
}

NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "worst", "disappointed", "waste", "cheap",
    "flimsy", "defective", "damaged", "broken", "useless", "noisy", "lags",
    "frustrating", "unhelpful", "misleading", "fake", "spam", "horrible",
    "awful", "drains", "heating", "slow", "stopped", "returned", "refund",
    "disappointing", "weak", "low",
}

NEGATIONS = {"not", "no", "never", "hardly", "barely", "neither", "isnt", "wasnt", "doesnt", "dont"}
INTENSIFIERS = {"very", "extremely", "super", "absolutely", "highly", "really", "too"}


def clean_review_text(text: str) -> str:
    """Remove URLs, HTML tags/entities, bracketed tags, and extra punctuation/whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-zA-Z]+;", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def compute_lexicon_sentiment(cleaned_text: str) -> tuple[float, str]:
    """Score cleaned review text with negation and intensifier handling."""
    tokens = cleaned_text.split()
    if not tokens:
        return 0.0, "Neutral"

    score = 0.0
    for i, tok in enumerate(tokens):
        weight = 1.0
        if i > 0 and tokens[i - 1] in INTENSIFIERS:
            weight = 1.5
        negated = (i > 0 and tokens[i - 1] in NEGATIONS) or (i > 1 and tokens[i - 2] in NEGATIONS)

        if tok in POSITIVE_WORDS:
            score += (-weight if negated else weight)
        elif tok in NEGATIVE_WORDS:
            score += (weight * 0.5 if negated else -weight)

    norm_score = float(np.tanh(score / 2.5))
    if norm_score >= 0.15:
        label = "Positive"
    elif norm_score <= -0.15:
        label = "Negative"
    else:
        label = "Neutral"
    return round(norm_score, 4), label


def run_sentiment_analysis(df: pd.DataFrame, output_dir: str | Path = "outputs") -> dict:
    """Clean reviews, classify sentiment, compare across categories, and inspect rating mismatches."""
    out = Path(output_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    work_df = df.copy()
    work_df["raw_review"] = (work_df["review_title"] + " " + work_df["review_content"]).str.strip()
    work_df["cleaned_review"] = work_df["raw_review"].apply(clean_review_text)

    urls_removed_count = int(work_df["raw_review"].str.contains(r"https?://|www\.", regex=True, na=False).sum())

    scores_labels = work_df["cleaned_review"].apply(compute_lexicon_sentiment)
    work_df["sentiment_score"] = [s[0] for s in scores_labels]
    work_df["sentiment_label"] = [s[1] for s in scores_labels]

    # Secondary check: TF-IDF + Logistic Regression 5-fold CV accuracy on sentiment labels
    vec = TfidfVectorizer(max_features=500, stop_words="english")
    X_tfidf = vec.fit_transform(work_df["cleaned_review"])
    clf = LogisticRegression(max_iter=500, random_state=42)
    cv_acc = float(cross_val_score(clf, X_tfidf, work_df["sentiment_label"], cv=5).mean())

    # Category-level sentiment distribution
    cat_sent = (
        pd.crosstab(work_df["category"], work_df["sentiment_label"], normalize="index")
        .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0.0)
        .mul(100)
        .round(2)
        .reset_index()
    )
    cat_sent.to_csv(table_dir / "task3_category_sentiment.csv", index=False)

    # Identify rating vs sentiment mismatches
    high_rating_neg = work_df[(work_df["rating"] >= 4.0) & (work_df["sentiment_label"] == "Negative")]
    low_rating_pos = work_df[(work_df["rating"] <= 3.0) & (work_df["sentiment_label"] == "Positive")]
    mismatches = pd.concat([
        high_rating_neg.assign(mismatch_type="High Rating / Negative Review"),
        low_rating_pos.assign(mismatch_type="Low Rating / Positive Review"),
    ])[["product_id", "product_name", "category", "rating", "sentiment_label", "sentiment_score", "mismatch_type", "cleaned_review"]]
    mismatches.to_csv(table_dir / "task3_rating_sentiment_mismatches.csv", index=False)

    # Top negative feedback terms
    neg_tokens = " ".join(work_df.loc[work_df["sentiment_label"] == "Negative", "cleaned_review"]).split()
    neg_counts = Counter(t for t in neg_tokens if t in NEGATIVE_WORDS)
    top_neg_terms = neg_counts.most_common(10)

    # Figure 1: Sentiment Distribution by Category (stacked bar)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_df = cat_sent.set_index("category")[["Positive", "Neutral", "Negative"]]
    plot_df.plot(kind="bar", stacked=True, color=["#10b981", "#94a3b8", "#ef4444"], ax=ax)
    ax.set_title("Review Sentiment Distribution Across Product Categories (%)")
    ax.set_ylabel("Percentage of Reviews (%)")
    ax.set_xlabel("Category")
    ax.legend(title="Sentiment", loc="upper right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "task3_sentiment_by_category.png", dpi=150)
    plt.close(fig)

    # Figure 2: Numerical Rating vs Sentiment Label
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=work_df, x="sentiment_label", y="rating",
        order=["Negative", "Neutral", "Positive"],
        hue="sentiment_label", hue_order=["Negative", "Neutral", "Positive"],
        palette={"Negative": "#ef4444", "Neutral": "#94a3b8", "Positive": "#10b981"},
        legend=False, ax=ax,
    )
    ax.set_title("Numerical Product Rating vs Classified Review Sentiment")
    ax.set_xlabel("Review Sentiment")
    ax.set_ylabel("Numerical Rating")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(fig_dir / "task3_rating_vs_sentiment.png", dpi=150)
    plt.close(fig)

    counts = work_df["sentiment_label"].value_counts().to_dict()
    return {
        "total_reviews": len(work_df),
        "urls_cleaned_from_reviews": urls_removed_count,
        "sentiment_counts": counts,
        "tfidf_logreg_cv_accuracy": round(cv_acc, 4),
        "high_rating_negative_review_count": len(high_rating_neg),
        "low_rating_positive_review_count": len(low_rating_pos),
        "top_negative_terms": top_neg_terms,
        "df_with_sentiment": work_df,
    }
