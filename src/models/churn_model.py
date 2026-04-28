from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from src.features.engineer import get_feature_matrix
from src.utils.logger import get_logger, log_event


logger = get_logger(__name__)


@dataclass
class ChurnTrainingResult:
    auc: float
    report: str


class ChurnModelService:
    def __init__(self, params: Dict):
        self.params = params
        self.model = self._build_model()
        self.feature_columns: List[str] = []

    def _build_model(self):
        try:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=self.params.get("n_estimators", 200),
                max_depth=self.params.get("max_depth", 5),
                learning_rate=self.params.get("learning_rate", 0.06),
                subsample=self.params.get("subsample", 0.9),
                colsample_bytree=self.params.get("colsample_bytree", 0.9),
                scale_pos_weight=self.params.get("scale_pos_weight", 1.0),
                eval_metric=self.params.get("eval_metric", "logloss"),
                random_state=42,
                n_jobs=4,
            )
        except Exception as exc:
            log_event(
                logger,
                "XGBoost unavailable, using HistGradientBoosting fallback",
                {"error": str(exc)},
            )
            return HistGradientBoostingClassifier(
                max_depth=self.params.get("max_depth", 5),
                learning_rate=self.params.get("learning_rate", 0.06),
                max_iter=self.params.get("n_estimators", 200),
                random_state=42,
            )

    def train(self, df: pd.DataFrame, test_size: float = 0.2) -> ChurnTrainingResult:
        X = get_feature_matrix(df)
        y = df["churn"]
        self.feature_columns = list(X.columns)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        self.model.fit(X_train, y_train)
        val_probs = self.model.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)

        auc = roc_auc_score(y_val, val_probs)
        report = classification_report(y_val, val_preds)
        log_event(logger, "Trained churn model", {"auc": auc, "rows": len(df)})
        return ChurnTrainingResult(auc=auc, report=report)

    def predict(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        X = get_feature_matrix(df)
        churn_prob = self.model.predict_proba(X[self.feature_columns])[:, 1]
        churn_pred = (churn_prob >= 0.5).astype(int)
        log_event(logger, "Generated churn predictions", {"rows": len(df)})
        return pd.Series(churn_prob), pd.Series(churn_pred)

    def save(self, model_path: str) -> None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_columns": self.feature_columns}, model_path)
        log_event(logger, "Saved churn model", {"path": model_path})

    @staticmethod
    def load(model_path: str) -> "ChurnModelService":
        payload = joblib.load(model_path)
        service = ChurnModelService(params={})
        service.model = payload["model"]
        service.feature_columns = payload["feature_columns"]
        log_event(logger, "Loaded churn model", {"path": model_path})
        return service
