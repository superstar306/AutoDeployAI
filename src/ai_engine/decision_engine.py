"""AI Decision Engine — central coordinator for deployment approval decisions."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from .ml_models import DeploymentClassifier
from .reinforcement_learning import RLAgent

logger = logging.getLogger(__name__)


@dataclass
class DecisionResult:
    approved: bool
    confidence: float
    reason: str
    risk_factors: list[str]
    suggested_action: str


class DeploymentDecisionEngine:
    """
    Combines a supervised classifier and an RL agent to decide whether a
    deployment should proceed, be held, or trigger an automatic rollback.
    """

    def __init__(
        self,
        classifier: DeploymentClassifier,
        rl_agent: RLAgent,
        config: dict[str, Any],
    ) -> None:
        self.classifier = classifier
        self.rl_agent = rl_agent
        self.confidence_threshold: float = config.get("confidence_threshold", 0.85)
        self.rollback_threshold: float = config.get("rollback_threshold", 0.40)

    def evaluate(self, metrics: dict[str, float]) -> DecisionResult:
        """Main entry point for a deployment gate evaluation."""
        feature_vector = self._build_features(metrics)

        ml_proba = self.classifier.predict_proba(feature_vector)
        success_probability = float(ml_proba[1])

        rl_action, rl_confidence = self.rl_agent.act(feature_vector)

        combined_confidence = 0.6 * success_probability + 0.4 * rl_confidence
        risk_factors = self._identify_risk_factors(metrics)

        if combined_confidence >= self.confidence_threshold:
            return DecisionResult(
                approved=True,
                confidence=combined_confidence,
                reason="Metrics within acceptable range; high deployment success probability.",
                risk_factors=risk_factors,
                suggested_action="deploy",
            )
        elif combined_confidence <= self.rollback_threshold:
            return DecisionResult(
                approved=False,
                confidence=combined_confidence,
                reason="Critical metrics indicate high failure risk; rollback recommended.",
                risk_factors=risk_factors,
                suggested_action="rollback",
            )
        else:
            return DecisionResult(
                approved=False,
                confidence=combined_confidence,
                reason="Insufficient confidence for automated deployment; manual review required.",
                risk_factors=risk_factors,
                suggested_action="hold",
            )

    def _build_features(self, metrics: dict[str, float]) -> np.ndarray:
        keys = [
            "error_rate",
            "p50_latency_ms",
            "p99_latency_ms",
            "cpu_usage",
            "memory_usage",
            "request_rate",
            "db_query_latency_ms",
            "cache_hit_rate",
        ]
        return np.array([metrics.get(k, 0.0) for k in keys], dtype=np.float32)

    def _identify_risk_factors(self, metrics: dict[str, float]) -> list[str]:
        factors = []
        if metrics.get("error_rate", 0) > 1.0:
            factors.append(f"Elevated error rate: {metrics['error_rate']:.2f}%")
        if metrics.get("p99_latency_ms", 0) > 400:
            factors.append(f"High p99 latency: {metrics['p99_latency_ms']:.0f}ms")
        if metrics.get("cpu_usage", 0) > 80:
            factors.append(f"CPU usage: {metrics['cpu_usage']:.1f}%")
        if metrics.get("memory_usage", 0) > 85:
            factors.append(f"Memory usage: {metrics['memory_usage']:.1f}%")
        return factors
