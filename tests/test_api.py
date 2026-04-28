import pandas as pd
from fastapi.testclient import TestClient

from src.api.app import app, state


class DummyChurnService:
    def predict(self, df):
        return pd.Series([0.72]), pd.Series([1])


class DummyUpliftService:
    def predict_uplift(self, df):
        return pd.Series([0.13])


class DummyShapService:
    def explain_customer(self, df):
        return {
            "top_factors": [
                {"feature": "complaints", "shap_value": 0.41},
                {"feature": "last_activity_days", "shap_value": 0.28},
            ]
        }


def _inject_state():
    state.churn_service = DummyChurnService()
    state.uplift_service = DummyUpliftService()
    state.shap_service = DummyShapService()
    state.config = {
        "thresholds": {
            "high_churn_probability": 0.65,
            "low_engagement_score": 35,
            "high_complaints": 3,
            "high_value_spend": 120,
        },
        "economics": {
            "intervention_costs": {
                "discount_offer": 8.0,
                "support_call": 15.0,
                "premium_retention_offer": 25.0,
                "engagement_nudge": 3.0,
            },
            "avg_monthly_margin_rate": 0.35,
            "retained_months_value": 6,
            "min_positive_roi": 0.0,
        },
    }


def _payload():
    return {
        "customer_id": 1,
        "tenure": 8,
        "usage_frequency": 2.5,
        "last_activity_days": 42,
        "monthly_spend": 110.0,
        "support_tickets": 3,
        "complaints": 2,
        "engagement_score": 28.0,
    }


def test_predict_endpoint():
    _inject_state()
    with TestClient(app) as client:
        response = client.post("/predict", json=_payload())

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] in [0, 1]


def test_explain_endpoint():
    _inject_state()
    with TestClient(app) as client:
        response = client.post("/explain", json=_payload())

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["top_factors"], list)
    assert len(body["top_factors"]) >= 1


def test_recommend_and_optimize_endpoints():
    _inject_state()
    with TestClient(app) as client:
        rec_resp = client.post("/recommend", json=_payload())
        opt_resp = client.post("/optimize", json=_payload())

    assert rec_resp.status_code == 200
    assert opt_resp.status_code == 200

    rec_body = rec_resp.json()
    opt_body = opt_resp.json()

    assert rec_body["action"] in {
        "discount_offer",
        "support_call",
        "premium_retention_offer",
        "engagement_nudge",
    }
    assert "expected_roi" in opt_body
