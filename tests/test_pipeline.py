import pandas as pd

from src.data.pipeline import clean_data


def test_clean_data_handles_missing_values():
    df = pd.DataFrame(
        {
            "customer_id": [1, 2],
            "tenure": [12, None],
            "usage_frequency": [5.0, 3.0],
            "last_activity_days": [10, 20],
            "monthly_spend": [50.0, 75.0],
            "support_tickets": [1, 0],
            "complaints": [0, 1],
            "engagement_score": [70.0, 55.0],
            "churn": [0, 1],
        }
    )

    cleaned = clean_data(df)
    assert cleaned.isna().sum().sum() == 0
    assert set(cleaned["churn"].unique()).issubset({0, 1})
