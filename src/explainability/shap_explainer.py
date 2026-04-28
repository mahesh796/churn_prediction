from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.features.engineer import get_feature_matrix
from src.utils.logger import get_logger, log_event


logger = get_logger(__name__)


class ShapExplainabilityService:
    def __init__(self, churn_model, feature_columns: List[str]):
        import shap

        self.feature_columns = feature_columns
        self.explainer = shap.TreeExplainer(churn_model)

    def compute_shap_values(self, df: pd.DataFrame) -> np.ndarray:
        X = get_feature_matrix(df)[self.feature_columns]
        shap_values = self.explainer.shap_values(X)
        log_event(logger, "Computed SHAP values", {"rows": len(df)})
        return np.array(shap_values)

    def global_importance(self, shap_values: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
        X = get_feature_matrix(df)[self.feature_columns]
        mean_abs = np.abs(shap_values).mean(axis=0)
        imp = pd.DataFrame({"feature": X.columns, "importance": mean_abs}).sort_values(
            "importance", ascending=False
        )
        return imp

    def explain_customer(self, df_row: pd.DataFrame) -> Dict:
        X = get_feature_matrix(df_row)[self.feature_columns]
        shap_values = self.explainer.shap_values(X)
        contributions = {
            col: float(val) for col, val in zip(self.feature_columns, np.array(shap_values)[0])
        }
        top = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        return {
            "top_factors": [{"feature": k, "shap_value": v} for k, v in top],
            "all_factors": contributions,
        }

    @staticmethod
    def save_artifacts(shap_values: np.ndarray, importance: pd.DataFrame, shap_path: str, imp_path: str) -> None:
        Path(shap_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(shap_path, shap_values)
        importance.to_csv(imp_path, index=False)
        log_event(logger, "Saved SHAP artifacts", {"shap_path": shap_path, "importance_path": imp_path})
