from __future__ import annotations

from pydantic import BaseModel, Field


class CustomerRequest(BaseModel):
    customer_id: int = Field(..., ge=1)
    tenure: int = Field(..., ge=1)
    usage_frequency: float = Field(..., ge=0)
    last_activity_days: int = Field(..., ge=0)
    monthly_spend: float = Field(..., ge=0)
    support_tickets: int = Field(..., ge=0)
    complaints: int = Field(..., ge=0)
    engagement_score: float = Field(..., ge=0, le=100)


class PredictResponse(BaseModel):
    churn_probability: float
    churn_prediction: int


class ExplainResponse(BaseModel):
    top_factors: list


class RecommendResponse(BaseModel):
    action: str
    reason: str
    churn_probability: float
    predicted_uplift: float


class OptimizeResponse(BaseModel):
    should_target: bool
    action_cost: float
    customer_value: float
    expected_saved_revenue: float
    expected_net_value: float
    expected_roi: float
    action: str
    predicted_uplift: float
