from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.features.engineer import get_feature_matrix
from src.utils.logger import get_logger, log_event


logger = get_logger(__name__)


def simulate_treatment_outcome(df: pd.DataFrame, churn_probability: pd.Series, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()

    treatment = rng.binomial(1, 0.5, len(out))
    base_retention_prob = np.clip(1.0 - churn_probability.values, 0.02, 0.98)

    # Heterogeneous treatment effect: stronger when engagement is low and complaints are moderate.
    true_uplift = (
        0.12
        - 0.002 * out["engagement_score"].values
        + 0.015 * np.minimum(out["complaints"].values, 4)
        + 0.0015 * out["monthly_spend"].values
        - 0.0009 * out["last_activity_days"].values
    )
    true_uplift = np.clip(true_uplift, -0.15, 0.35)

    treated_prob = np.clip(base_retention_prob + true_uplift, 0.01, 0.99)
    control_prob = np.clip(base_retention_prob, 0.01, 0.99)
    retained = np.where(
        treatment == 1,
        rng.binomial(1, treated_prob),
        rng.binomial(1, control_prob),
    )

    out["treatment"] = treatment
    out["retained"] = retained
    out["true_uplift"] = true_uplift
    return out


class TwoModelUpliftService:
    def __init__(self, params: Dict):
        self.params = params
        self.treatment_model = self._build_model()
        self.control_model = self._build_model()
        self.feature_columns = []

    def _build_model(self):
        try:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=self.params.get("n_estimators", 180),
                max_depth=self.params.get("max_depth", 4),
                learning_rate=self.params.get("learning_rate", 0.07),
                subsample=self.params.get("subsample", 0.9),
                colsample_bytree=self.params.get("colsample_bytree", 0.9),
                eval_metric="logloss",
                random_state=42,
                n_jobs=4,
            )
        except Exception as exc:
            log_event(
                logger,
                "XGBoost unavailable for uplift, using HistGradientBoosting fallback",
                {"error": str(exc)},
            )
            return HistGradientBoostingClassifier(
                max_depth=self.params.get("max_depth", 4),
                learning_rate=self.params.get("learning_rate", 0.07),
                max_iter=self.params.get("n_estimators", 180),
                random_state=42,
            )

    def train(self, df: pd.DataFrame) -> None:
        X = get_feature_matrix(df)
        self.feature_columns = list(X.columns)

        treated = df[df["treatment"] == 1]
        control = df[df["treatment"] == 0]

        X_t, y_t = get_feature_matrix(treated), treated["retained"]
        X_c, y_c = get_feature_matrix(control), control["retained"]

        self.treatment_model.fit(X_t, y_t)
        self.control_model.fit(X_c, y_c)

        log_event(
            logger,
            "Trained uplift two-model",
            {"treated_rows": len(treated), "control_rows": len(control)},
        )

    def predict_uplift(self, df: pd.DataFrame) -> pd.Series:
        X = get_feature_matrix(df)[self.feature_columns]
        p_treatment = self.treatment_model.predict_proba(X)[:, 1]
        p_control = self.control_model.predict_proba(X)[:, 1]
        uplift = p_treatment - p_control
        return pd.Series(uplift)

    def save(self, treatment_model_path: str, control_model_path: str) -> None:
        Path(treatment_model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.treatment_model, "feature_columns": self.feature_columns},
            treatment_model_path,
        )
        joblib.dump(
            {"model": self.control_model, "feature_columns": self.feature_columns},
            control_model_path,
        )
        log_event(logger, "Saved uplift models", {"treatment_path": treatment_model_path, "control_path": control_model_path})

    @staticmethod
    def load(treatment_model_path: str, control_model_path: str) -> "TwoModelUpliftService":
        treatment_payload = joblib.load(treatment_model_path)
        control_payload = joblib.load(control_model_path)

        service = TwoModelUpliftService(params={})
        service.treatment_model = treatment_payload["model"]
        service.control_model = control_payload["model"]
        service.feature_columns = treatment_payload["feature_columns"]
        return service
