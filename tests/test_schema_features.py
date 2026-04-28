import pandas as pd
import pytest

from src.data.schema import SchemaValidationError, validate_schema
from src.features.engineer import FEATURE_COLUMNS, engineer_features


def _valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 2, 3],
            "tenure": [5, 10, 20],
            "usage_frequency": [2.0, 4.0, 8.5],
            "last_activity_days": [30, 15, 7],
            "monthly_spend": [40.0, 70.0, 130.0],
            "support_tickets": [1, 0, 2],
            "complaints": [0, 1, 0],
            "engagement_score": [35.0, 55.0, 80.0],
            "churn": [1, 0, 0],
        }
    )


def test_validate_schema_accepts_valid_data():
    df = _valid_df()
    validate_schema(df)


def test_validate_schema_rejects_missing_columns():
    df = _valid_df().drop(columns=["complaints"])
    with pytest.raises(SchemaValidationError):
        validate_schema(df)


def test_engineer_features_contains_all_feature_columns():
    df = _valid_df()
    features = engineer_features(df)

    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert features[FEATURE_COLUMNS].isna().sum().sum() == 0
