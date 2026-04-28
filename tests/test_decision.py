import pandas as pd

from src.decision.recommendation_engine import recommend_intervention
from src.decision.roi_optimizer import compute_roi_decision


def test_decision_logic_and_roi():
    customer = pd.Series(
        {
            "engagement_score": 20,
            "complaints": 4,
            "monthly_spend": 150,
        }
    )

    thresholds = {
        "low_engagement_score": 35,
        "high_complaints": 3,
        "high_value_spend": 120,
        "high_churn_probability": 0.65,
    }

    economics = {
        "intervention_costs": {
            "discount_offer": 8.0,
            "support_call": 15.0,
            "premium_retention_offer": 25.0,
            "engagement_nudge": 3.0,
        },
        "avg_monthly_margin_rate": 0.35,
        "retained_months_value": 6,
    }

    rec = recommend_intervention(customer, churn_probability=0.72, thresholds=thresholds)
    roi = compute_roi_decision(
        customer,
        churn_probability=0.72,
        uplift_score=0.18,
        action=rec["action"],
        economics=economics,
        min_roi=0.0,
    )

    assert rec["action"] == "support_call"
    assert isinstance(roi["should_target"], bool)
