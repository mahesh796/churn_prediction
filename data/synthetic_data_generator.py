from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_synthetic_customers(n_customers: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_id = np.arange(1, n_customers + 1)
    tenure = rng.integers(1, 61, size=n_customers)
    usage_frequency = np.clip(rng.normal(10, 4, size=n_customers), 0.5, 25)
    last_activity_days = np.clip((rng.exponential(scale=18, size=n_customers)).astype(int), 0, 120)
    monthly_spend = np.clip(rng.normal(90, 35, size=n_customers), 10, 300)
    support_tickets = np.clip(rng.poisson(1.8, size=n_customers), 0, 15)
    complaints = np.clip(rng.poisson(0.9, size=n_customers), 0, 10)

    engagement_score = np.clip(
        70
        + 1.8 * usage_frequency
        - 0.35 * last_activity_days
        - 5.0 * complaints
        - 1.5 * support_tickets
        + rng.normal(0, 8, size=n_customers),
        0,
        100,
    )

    # Realistic churn pattern: complaints and inactivity increase churn, frequent usage lowers churn.
    churn_logit = (
        -2.3
        + 0.28 * complaints
        - 0.18 * usage_frequency
        + 0.03 * last_activity_days
        - 0.015 * engagement_score
        + 0.006 * (120 - np.minimum(tenure, 120))
        + 0.01 * support_tickets
    )
    churn_prob = np.clip(_sigmoid(churn_logit), 0.02, 0.95)
    churn = rng.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure": tenure,
            "usage_frequency": np.round(usage_frequency, 2),
            "last_activity_days": last_activity_days,
            "monthly_spend": np.round(monthly_spend, 2),
            "support_tickets": support_tickets,
            "complaints": complaints,
            "engagement_score": np.round(engagement_score, 2),
            "churn": churn,
        }
    )
    return df


def save_dataset(df: pd.DataFrame, output_path: str | Path = "data/raw/customers.csv") -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)


if __name__ == "__main__":
    dataset = generate_synthetic_customers(n_customers=5000, seed=42)
    save_dataset(dataset)
    print(f"Saved dataset to data/raw/customers.csv with shape {dataset.shape}")
