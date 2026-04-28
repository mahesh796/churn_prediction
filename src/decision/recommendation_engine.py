from __future__ import annotations

from typing import Dict

import pandas as pd


def recommend_intervention(customer: pd.Series, churn_probability: float, thresholds: Dict) -> Dict:
    low_engagement = customer["engagement_score"] <= thresholds["low_engagement_score"]
    high_complaints = customer["complaints"] >= thresholds["high_complaints"]
    high_value = customer["monthly_spend"] >= thresholds["high_value_spend"]

    if high_complaints:
        action = "support_call"
        reason = "High complaint volume indicates unresolved service pain points."
    elif high_value and churn_probability >= thresholds["high_churn_probability"]:
        action = "premium_retention_offer"
        reason = "High-value customer with elevated churn risk."
    elif low_engagement:
        action = "discount_offer"
        reason = "Low engagement signals value reinforcement needed."
    else:
        action = "engagement_nudge"
        reason = "Moderate risk profile suitable for low-cost engagement outreach."

    return {
        "action": action,
        "reason": reason,
        "churn_probability": round(float(churn_probability), 4),
    }
