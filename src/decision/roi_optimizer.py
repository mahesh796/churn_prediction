from __future__ import annotations

from typing import Dict

import pandas as pd


def calculate_customer_value(monthly_spend: float, margin_rate: float, retained_months: int) -> float:
    return monthly_spend * margin_rate * retained_months


def compute_roi_decision(
    customer: pd.Series,
    churn_probability: float,
    uplift_score: float,
    action: str,
    economics: Dict,
    min_roi: float,
) -> Dict:
    intervention_cost = economics["intervention_costs"][action]
    customer_value = calculate_customer_value(
        monthly_spend=float(customer["monthly_spend"]),
        margin_rate=float(economics["avg_monthly_margin_rate"]),
        retained_months=int(economics["retained_months_value"]),
    )

    expected_saved_revenue = max(0.0, uplift_score) * customer_value
    expected_net_value = expected_saved_revenue - intervention_cost
    expected_roi = expected_net_value / intervention_cost

    should_target = (uplift_score > 0) and (expected_roi >= min_roi) and (churn_probability > 0.35)

    return {
        "should_target": bool(should_target),
        "action_cost": round(intervention_cost, 2),
        "customer_value": round(customer_value, 2),
        "expected_saved_revenue": round(expected_saved_revenue, 2),
        "expected_net_value": round(expected_net_value, 2),
        "expected_roi": round(expected_roi, 4),
    }


def find_optimal_threshold(df: pd.DataFrame, uplift_col: str = "predicted_uplift", roi_col: str = "expected_roi") -> Dict:
    thresholds = sorted(df[uplift_col].quantile([0.5, 0.6, 0.7, 0.8, 0.9]).tolist())
    best = {"threshold": 0.0, "avg_roi": -1e9, "target_count": 0}

    for t in thresholds:
        subset = df[df[uplift_col] >= t]
        if subset.empty:
            continue
        avg_roi = subset[roi_col].mean()
        if avg_roi > best["avg_roi"]:
            best = {"threshold": float(t), "avg_roi": float(avg_roi), "target_count": int(len(subset))}

    return best
