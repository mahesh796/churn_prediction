from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import validate_schema
from src.utils.logger import get_logger, log_event


logger = get_logger(__name__)


def load_data(path: str) -> pd.DataFrame:
    log_event(logger, "Loading raw data", {"path": path})
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    log_event(logger, "Cleaning data", {"rows": len(df)})

    numeric_cols = [
        "tenure",
        "usage_frequency",
        "last_activity_days",
        "monthly_spend",
        "support_tickets",
        "complaints",
        "engagement_score",
        "churn",
    ]
    for col in numeric_cols:
        if col in df.columns:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

    df = df.drop_duplicates(subset=["customer_id"])

    df["tenure"] = np.clip(df["tenure"], 1, 120).astype(int)
    df["last_activity_days"] = np.clip(df["last_activity_days"], 0, 365).astype(int)
    df["support_tickets"] = np.clip(df["support_tickets"], 0, 50).astype(int)
    df["complaints"] = np.clip(df["complaints"], 0, 50).astype(int)
    df["churn"] = df["churn"].round().astype(int)

    validate_schema(df)
    return df


def save_processed_data(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log_event(logger, "Saved processed data", {"path": path, "rows": len(df)})


def run_data_pipeline(raw_path: str, processed_path: str) -> pd.DataFrame:
    df = load_data(raw_path)
    cleaned = clean_data(df)
    save_processed_data(cleaned, processed_path)
    return cleaned
