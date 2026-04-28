import pandas as pd

from src.models.churn_model import ChurnModelService


def test_model_predicts_probabilities():
    df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5, 6],
            "tenure": [2, 36, 12, 6, 20, 50],
            "usage_frequency": [1.0, 12.0, 4.0, 2.0, 7.0, 15.0],
            "last_activity_days": [60, 4, 20, 40, 10, 2],
            "monthly_spend": [40.0, 180.0, 80.0, 60.0, 100.0, 220.0],
            "support_tickets": [3, 0, 2, 1, 1, 0],
            "complaints": [2, 0, 1, 1, 0, 0],
            "engagement_score": [20.0, 88.0, 40.0, 35.0, 67.0, 92.0],
            "churn": [1, 0, 1, 1, 0, 0],
        }
    )

    service = ChurnModelService(params={"n_estimators": 20, "max_depth": 3})
    service.train(df, test_size=0.33)
    probs, preds = service.predict(df)

    assert len(probs) == len(df)
    assert len(preds) == len(df)
    assert probs.between(0, 1).all()
