"""Data loading and standard preprocessing utilities."""

from pathlib import Path
import re
import numpy as np
import pandas as pd

from src.generate_dataset import generate_ecommerce_dataset


def _parse_numeric_series(series: pd.Series) -> pd.Series:
    """Parse numeric values from strings containing currency symbols, commas, or %."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.replace(r"[^\d.\-]", "", regex=True)
        .replace("", np.nan)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_ecommerce_data(csv_path: str | Path = "data/ecommerce_products.csv") -> pd.DataFrame:
    """Load e-commerce dataset, generating a synthetic one if csv_path does not exist."""
    path = Path(csv_path)
    if not path.exists():
        generate_ecommerce_dataset(path)

    df = pd.read_csv(path)

    # Normalize column types cleanly (supports both synthetic and Kaggle Amazon Sales CSVs)
    for col in ["discounted_price", "actual_price", "discount_percentage", "rating", "rating_count"]:
        if col in df.columns:
            df[col] = _parse_numeric_series(df[col])

    # Simplify hierarchical categories (e.g., "Electronics|Accessories|Cables" -> "Electronics")
    if "category" in df.columns:
        df["category"] = (
            df["category"]
            .fillna("Unknown")
            .astype(str)
            .apply(lambda x: x.split("|")[0].strip())
        )

    # Fill missing text fields safely
    for text_col in ["product_name", "about_product", "review_title", "review_content"]:
        if text_col in df.columns:
            df[text_col] = df[text_col].fillna("").astype(str)

    # Drop rows where core numeric fields are completely missing
    core_cols = [c for c in ["discounted_price", "actual_price", "discount_percentage", "rating", "rating_count"] if c in df.columns]
    df = df.dropna(subset=core_cols).reset_index(drop=True)
    return df
