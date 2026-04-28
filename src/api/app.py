from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    CustomerRequest,
    ExplainResponse,
    OptimizeResponse,
    PredictResponse,
    RecommendResponse,
)
from src.config.settings import load_config
from src.decision.recommendation_engine import recommend_intervention
from src.decision.roi_optimizer import compute_roi_decision
from src.explainability.shap_explainer import ShapExplainabilityService
from src.models.churn_model import ChurnModelService
from src.uplift.two_model import TwoModelUpliftService
from src.utils.logger import get_logger, log_event


logger = get_logger(__name__)
app = FastAPI(title="Customer Churn Intelligence API", version="1.0.0")


class AppState:
    config = None
    churn_service: ChurnModelService | None = None
    uplift_service: TwoModelUpliftService | None = None
    shap_service: ShapExplainabilityService | None = None


state = AppState()


@app.on_event("startup")
def startup() -> None:
    state.config = load_config()
    paths = state.config["paths"]

    required = [paths["churn_model"], paths["uplift_treatment_model"], paths["uplift_control_model"]]
    missing = [p for p in required if not Path(p).exists()]
    if missing:
        log_event(logger, "API startup missing artifacts", {"missing": missing})
        return

    state.churn_service = ChurnModelService.load(paths["churn_model"])
    state.uplift_service = TwoModelUpliftService.load(
        paths["uplift_treatment_model"], paths["uplift_control_model"]
    )
    state.shap_service = ShapExplainabilityService(
        state.churn_service.model,
        state.churn_service.feature_columns,
    )
    log_event(logger, "API startup completed", {})


def _require_loaded() -> None:
    if state.churn_service is None or state.uplift_service is None or state.shap_service is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded. Run: python main.py --run-pipeline",
        )


def _to_dataframe(payload: CustomerRequest) -> pd.DataFrame:
    return pd.DataFrame([payload.model_dump()])


@app.get("/health")
def health() -> dict:
    ready = state.churn_service is not None and state.uplift_service is not None
    return {"status": "ok", "model_ready": ready}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: CustomerRequest) -> PredictResponse:
    _require_loaded()
    df = _to_dataframe(payload)
    probs, preds = state.churn_service.predict(df)
    log_event(logger, "API call /predict", {"customer_id": payload.customer_id})
    return PredictResponse(churn_probability=float(probs.iloc[0]), churn_prediction=int(preds.iloc[0]))


@app.post("/explain", response_model=ExplainResponse)
def explain(payload: CustomerRequest) -> ExplainResponse:
    _require_loaded()
    df = _to_dataframe(payload)
    explanation = state.shap_service.explain_customer(df)
    log_event(logger, "API call /explain", {"customer_id": payload.customer_id})
    return ExplainResponse(top_factors=explanation["top_factors"])


@app.post("/recommend", response_model=RecommendResponse)
def recommend(payload: CustomerRequest) -> RecommendResponse:
    _require_loaded()
    df = _to_dataframe(payload)

    churn_prob = float(state.churn_service.predict(df)[0].iloc[0])
    uplift = float(state.uplift_service.predict_uplift(df).iloc[0])

    recommendation = recommend_intervention(df.iloc[0], churn_prob, state.config["thresholds"])
    log_event(logger, "API call /recommend", {"customer_id": payload.customer_id})

    return RecommendResponse(
        action=recommendation["action"],
        reason=recommendation["reason"],
        churn_probability=float(churn_prob),
        predicted_uplift=float(round(uplift, 4)),
    )


@app.post("/optimize", response_model=OptimizeResponse)
def optimize(payload: CustomerRequest) -> OptimizeResponse:
    _require_loaded()
    df = _to_dataframe(payload)

    churn_prob = float(state.churn_service.predict(df)[0].iloc[0])
    uplift = float(state.uplift_service.predict_uplift(df).iloc[0])
    recommendation = recommend_intervention(df.iloc[0], churn_prob, state.config["thresholds"])

    roi_result = compute_roi_decision(
        customer=df.iloc[0],
        churn_probability=churn_prob,
        uplift_score=uplift,
        action=recommendation["action"],
        economics=state.config["economics"],
        min_roi=float(state.config["economics"]["min_positive_roi"]),
    )
    log_event(logger, "API call /optimize", {"customer_id": payload.customer_id})

    return OptimizeResponse(
        action=recommendation["action"],
        predicted_uplift=float(round(uplift, 4)),
        **roi_result,
    )
