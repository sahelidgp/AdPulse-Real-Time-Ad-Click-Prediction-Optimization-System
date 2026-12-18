import os
from typing import Tuple

import pandas as pd

from src.config import (
    ALL_FEATURES,
    CRITEO_HF_PARTITION,
    CRITEO_HF_REPO,
    DEFAULT_DATA_PATH,
    TARGET_COLUMN,
)


def download_criteo_sample(
    output_path: str = DEFAULT_DATA_PATH,
    n_rows: int = 150_000,
) -> str:
    """Download a real chronological slice from criteo/CriteoClickLogs on Hugging Face."""
    from huggingface_hub import hf_hub_download

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pq_path = hf_hub_download(CRITEO_HF_REPO, CRITEO_HF_PARTITION, repo_type="dataset")
    df = pd.read_parquet(pq_path).head(n_rows).copy()
    df.to_parquet(output_path, index=False, compression="snappy")
    return output_path


def load_criteo_data(
    data_path: str = DEFAULT_DATA_PATH,
    max_rows: int | None = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load the Criteo click log dataset from Parquet, downloading if missing."""
    if not os.path.exists(data_path):
        if not auto_download:
            raise FileNotFoundError(f"Dataset not found at {data_path}")
        download_criteo_sample(output_path=data_path)

    df = pd.read_parquet(data_path)
    if max_rows is not None and max_rows < len(df):
        df = df.iloc[:max_rows].copy()

    expected_cols = [TARGET_COLUMN] + ALL_FEATURES
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected Criteo columns: {missing}")

    return df[expected_cols].copy()


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Chronologically split click logs into train, validation/calibration, and held-out test sets."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return (
        train_df[ALL_FEATURES].copy(),
        val_df[ALL_FEATURES].copy(),
        test_df[ALL_FEATURES].copy(),
        train_df[TARGET_COLUMN].astype(int).copy(),
        val_df[TARGET_COLUMN].astype(int).copy(),
        test_df[TARGET_COLUMN].astype(int).copy(),
    )


def summarize_dataset(df: pd.DataFrame) -> dict:
    """Return class balance and missing-value statistics for EDA and reporting."""
    return {
        "rows": int(len(df)),
        "features": len(ALL_FEATURES),
        "positive_clicks": int(df[TARGET_COLUMN].sum()),
        "ctr": float(df[TARGET_COLUMN].mean()),
        "max_null_rate": float(df[ALL_FEATURES].isnull().mean().max()),
        "overall_null_rate": float(df[ALL_FEATURES].isnull().mean().mean()),
    }
