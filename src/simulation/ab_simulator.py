from __future__ import annotations

from typing import Dict

import pandas as pd


def simulate_ab_outcomes(df: pd.DataFrame) -> Dict:
    if df.empty:
        return {
            "targeted_customers": 0,
            "control_retention_rate": 0.0,
            "treatment_retention_rate": 0.0,
            "incremental_retention": 0.0,
            "incremental_revenue": 0.0,
        }

    control_retention_rate = (1 - df["churn_probability"]).mean()
    treatment_retention_rate = (1 - df["churn_probability"] + df["predicted_uplift"]).clip(0, 1).mean()
    incremental_retention = treatment_retention_rate - control_retention_rate

    incremental_revenue = (df["expected_saved_revenue"] - df["action_cost"]).sum()

    return {
        "targeted_customers": int(len(df)),
        "control_retention_rate": round(float(control_retention_rate), 4),
        "treatment_retention_rate": round(float(treatment_retention_rate), 4),
        "incremental_retention": round(float(incremental_retention), 4),
        "incremental_revenue": round(float(incremental_revenue), 2),
    }
