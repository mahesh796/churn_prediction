import pandas as pd

from src.decision.roi_optimizer import find_optimal_threshold
from src.simulation.ab_simulator import simulate_ab_outcomes


def test_find_optimal_threshold_returns_expected_keys():
    df = pd.DataFrame(
        {
            "predicted_uplift": [0.01, 0.03, 0.08, 0.1, 0.15, 0.2],
            "expected_roi": [-0.2, 0.1, 0.4, 0.35, 0.5, 0.7],
        }
    )

    result = find_optimal_threshold(df)
    assert set(result.keys()) == {"threshold", "avg_roi", "target_count"}
    assert result["target_count"] >= 1


def test_ab_simulator_metrics_shape():
    targeted = pd.DataFrame(
        {
            "churn_probability": [0.6, 0.7, 0.8],
            "predicted_uplift": [0.12, 0.09, 0.2],
            "expected_saved_revenue": [30.0, 40.0, 50.0],
            "action_cost": [8.0, 15.0, 25.0],
        }
    )

    metrics = simulate_ab_outcomes(targeted)
    assert metrics["targeted_customers"] == 3
    assert "incremental_revenue" in metrics
