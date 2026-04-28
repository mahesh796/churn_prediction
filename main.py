from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import uvicorn

from data.synthetic_data_generator import generate_synthetic_customers, save_dataset
from src.config.settings import load_config
from src.data.pipeline import run_data_pipeline
from src.decision.recommendation_engine import recommend_intervention
from src.decision.roi_optimizer import compute_roi_decision, find_optimal_threshold
from src.explainability.shap_explainer import ShapExplainabilityService
from src.models.churn_model import ChurnModelService
from src.simulation.ab_simulator import simulate_ab_outcomes
from src.uplift.two_model import TwoModelUpliftService, simulate_treatment_outcome
from src.utils.logger import get_logger, log_event


logger = get_logger(__name__)


def run_pipeline() -> pd.DataFrame:
    config = load_config()
    paths = config["paths"]

    raw_data_path = Path(paths["raw_data"])
    if not raw_data_path.exists():
        log_event(logger, "Raw data not found, generating synthetic data", {"path": str(raw_data_path)})
        raw_df = generate_synthetic_customers(
            n_customers=config["data"]["n_customers"], seed=config["project"]["random_seed"]
        )
        save_dataset(raw_df, raw_data_path)

    df = run_data_pipeline(paths["raw_data"], paths["processed_data"])

    churn_service = ChurnModelService(config["model"]["churn"])
    training_result = churn_service.train(df, test_size=config["data"]["test_size"])
    churn_service.save(paths["churn_model"])
    log_event(logger, "Churn training complete", {"auc": training_result.auc, "report": training_result.report})

    churn_probs, _ = churn_service.predict(df)

    shap_service = ShapExplainabilityService(churn_service.model, churn_service.feature_columns)
    shap_values = shap_service.compute_shap_values(df)
    global_importance = shap_service.global_importance(shap_values, df)
    ShapExplainabilityService.save_artifacts(
        shap_values, global_importance, paths["shap_values"], paths["global_importance"]
    )

    uplift_train_df = simulate_treatment_outcome(df, churn_probs, seed=config["project"]["random_seed"])
    uplift_service = TwoModelUpliftService(config["model"]["uplift"])
    uplift_service.train(uplift_train_df)
    uplift_service.save(paths["uplift_treatment_model"], paths["uplift_control_model"])

    predicted_uplift = uplift_service.predict_uplift(df)

    scored_rows = []
    for idx, row in df.iterrows():
        p_churn = float(churn_probs.iloc[idx])
        uplift = float(predicted_uplift.iloc[idx])
        recommendation = recommend_intervention(row, p_churn, config["thresholds"])
        roi = compute_roi_decision(
            customer=row,
            churn_probability=p_churn,
            uplift_score=uplift,
            action=recommendation["action"],
            economics=config["economics"],
            min_roi=float(config["economics"]["min_positive_roi"]),
        )

        scored_rows.append(
            {
                "customer_id": int(row["customer_id"]),
                "churn_probability": p_churn,
                "predicted_uplift": uplift,
                "recommended_action": recommendation["action"],
                **roi,
            }
        )

    scored_df = pd.DataFrame(scored_rows)
    optimal_threshold = find_optimal_threshold(scored_df)

    targeted = scored_df[
        (scored_df["predicted_uplift"] >= optimal_threshold["threshold"])
        & (scored_df["should_target"])
    ]

    simulation = simulate_ab_outcomes(targeted)

    scored_out = Path("data/processed/decision_scores.csv")
    scored_out.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(scored_out, index=False)

    log_event(
        logger,
        "Pipeline finished",
        {
            "optimal_threshold": optimal_threshold,
            "simulation": simulation,
            "scored_rows": len(scored_df),
            "targeted_rows": len(targeted),
        },
    )

    print("Pipeline complete")
    print(f"AUC: {training_result.auc:.4f}")
    print(f"Optimal uplift threshold: {optimal_threshold['threshold']:.4f}")
    print(f"Targeted customers: {len(targeted)}")
    print(f"Incremental revenue estimate: {simulation['incremental_revenue']:.2f}")

    return scored_df


def run_api() -> None:
    config = load_config()
    uvicorn.run("src.api.app:app", host=config["api"]["host"], port=config["api"]["port"], reload=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Intelligence System")
    parser.add_argument("--run-pipeline", action="store_true", help="Run end-to-end training and optimization pipeline")
    parser.add_argument("--run-api", action="store_true", help="Run FastAPI service")
    args = parser.parse_args()

    if args.run_pipeline:
        run_pipeline()
    if args.run_api:
        run_api()
    if not args.run_pipeline and not args.run_api:
        parser.print_help()
