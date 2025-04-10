"""Supervised ML models for deployment risk classification."""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class DeploymentClassifier:
    """
    Binary classifier: predicts P(deployment succeeds) given a feature vector
    of pre-deployment metrics.  Uses a GradientBoosting model by default with
    a RandomForest fallback ensemble.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self._pipeline: Pipeline | None = None
        if model_path and Path(model_path).exists():
            self.load(model_path)
        else:
            self._pipeline = self._build_pipeline()
            logger.warning("No saved model found; using untrained pipeline")

    def _build_pipeline(self) -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                random_state=42,
            )),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DeploymentClassifier":
        assert self._pipeline is not None
        self._pipeline.fit(X, y)
        logger.info("Classifier trained", extra={"n_samples": len(X)})
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        assert self._pipeline is not None
        x = features.reshape(1, -1) if features.ndim == 1 else features
        return self._pipeline.predict_proba(x)[0]

    def predict(self, features: np.ndarray) -> int:
        return int(self.predict_proba(features)[1] >= 0.5)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._pipeline, f)
        logger.info("Model saved", extra={"path": path})

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self._pipeline = pickle.load(f)
        logger.info("Model loaded", extra={"path": path})


class EnsembleClassifier:
    """Soft-voting ensemble of GBT + RandomForest for improved calibration."""

    def __init__(self) -> None:
        self.gbt = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
        self.rf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsembleClassifier":
        Xs = self.scaler.fit_transform(X)
        self.gbt.fit(Xs, y)
        self.rf.fit(Xs, y)
        self._fitted = True
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted")
        x = self.scaler.transform(features.reshape(1, -1) if features.ndim == 1 else features)
        gbt_p = self.gbt.predict_proba(x)[0]
        rf_p = self.rf.predict_proba(x)[0]
        return (gbt_p + rf_p) / 2.0


def build_training_dataset(
    deployment_records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw deployment records into (X, y) arrays for training."""
    feature_keys = [
        "error_rate", "p50_latency_ms", "p99_latency_ms",
        "cpu_usage", "memory_usage", "request_rate",
        "db_query_latency_ms", "cache_hit_rate",
    ]
    X, y = [], []
    for record in deployment_records:
        metrics = record.get("pre_deploy_metrics", {})
        row = [float(metrics.get(k, 0.0)) for k in feature_keys]
        label = 1 if record.get("outcome") == "success" else 0
        X.append(row)
        y.append(label)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)
