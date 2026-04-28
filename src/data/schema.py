from __future__ import annotations

from typing import Dict

import pandas as pd


REQUIRED_SCHEMA: Dict[str, str] = {
    "customer_id": "int64",
    "tenure": "int64",
    "usage_frequency": "float64",
    "last_activity_days": "int64",
    "monthly_spend": "float64",
    "support_tickets": "int64",
    "complaints": "int64",
    "engagement_score": "float64",
    "churn": "int64",
}


class SchemaValidationError(ValueError):
    pass


def validate_schema(df: pd.DataFrame) -> None:
    missing_cols = [col for col in REQUIRED_SCHEMA if col not in df.columns]
    if missing_cols:
        raise SchemaValidationError(f"Missing columns: {missing_cols}")

    for col, expected in REQUIRED_SCHEMA.items():
        if col not in df.columns:
            continue
        actual = str(df[col].dtype)
        if expected.startswith("float") and actual.startswith("int"):
            continue
        if actual != expected and not (expected.startswith("float") and actual.startswith("float")):
            raise SchemaValidationError(
                f"Column '{col}' expected type '{expected}' but got '{actual}'"
            )

    if not set(df["churn"].unique()).issubset({0, 1}):
        raise SchemaValidationError("churn column must be binary (0/1)")
