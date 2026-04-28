import pandas as pd

from src.models.churn_model import ChurnModelService
from src.uplift.two_model import TwoModelUpliftService, simulate_treatment_outcome


def _sample_df(n: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(1, n + 1):
        rows.append(
            {
                "customer_id": i,
                "tenure": max(1, i % 60),
                "usage_frequency": float((i % 12) + 1),
                "last_activity_days": int((i * 3) % 90),
                "monthly_spend": float(30 + (i % 200)),
                "support_tickets": int(i % 4),
                "complaints": int(i % 3),
                "engagement_score": float(20 + (i % 80)),
                "churn": int((i % 5) == 0),
            }
        )
    return pd.DataFrame(rows)


def test_two_model_uplift_predicts_values():
    df = _sample_df()

    churn_service = ChurnModelService(params={"n_estimators": 30, "max_depth": 3})
    churn_service.train(df, test_size=0.25)
    churn_probs, _ = churn_service.predict(df)

    uplift_df = simulate_treatment_outcome(df, churn_probs, seed=42)
    service = TwoModelUpliftService(params={"n_estimators": 30, "max_depth": 3})
    service.train(uplift_df)

    uplift = service.predict_uplift(df)
    assert len(uplift) == len(df)
    assert uplift.notna().all()
