from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, log_event


logger = get_logger(__name__)


FEATURE_COLUMNS = [
    "tenure",
    "usage_frequency",
    "last_activity_days",
    "monthly_spend",
    "support_tickets",
    "complaints",
    "engagement_score",
    "recency",
    "frequency",
    "monetary",
    "engagement_trend",
    "rolling_usage_3m",
    "rolling_spend_3m",
    "complaint_rate",
    "health_score",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()

    features["recency"] = features["last_activity_days"]
    features["frequency"] = features["usage_frequency"]
    features["monetary"] = features["monthly_spend"]

    trend_baseline = 0.6 * features["usage_frequency"] + 0.4 * (features["tenure"] / 6)
    features["engagement_trend"] = features["engagement_score"] - 2.0 * trend_baseline

    smoothing = np.exp(-features["tenure"] / 12.0)
    features["rolling_usage_3m"] = features["usage_frequency"] * (1 - smoothing)
    features["rolling_spend_3m"] = features["monthly_spend"] * (1 - np.exp(-features["tenure"] / 10.0))

    features["complaint_rate"] = features["complaints"] / (features["support_tickets"] + 1)

    # Health score balances engagement, recency, complaints, and spending value.
    features["health_score"] = (
        0.35 * features["engagement_score"]
        + 0.20 * np.clip(30 - features["last_activity_days"], 0, 30)
        + 0.20 * np.clip(20 - 4 * features["complaints"], 0, 20)
        + 0.25 * np.clip(features["monthly_spend"] / 10, 0, 25)
    )

    log_event(logger, "Engineered features", {"columns": FEATURE_COLUMNS})
    return features


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    engineered = engineer_features(df)
    return engineered[FEATURE_COLUMNS]
