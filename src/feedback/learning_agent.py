"""Feedback loop — feeds deployment outcomes back into the RL and ML models."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..ai_engine.reinforcement_learning import RLAgent
from ..ai_engine.ml_models import DeploymentClassifier, build_training_dataset

logger = logging.getLogger(__name__)


@dataclass
class DeploymentOutcome:
    deployment_id: str
    app: str
    image_tag: str
    pre_deploy_metrics: dict[str, float]
    post_deploy_metrics: dict[str, float]
    outcome: str  # "success" | "degraded" | "failed"
    rollback_triggered: bool
    ai_action_taken: int
    completed_at: datetime


class FeedbackCollector:
    """Accumulates deployment outcomes until a retraining batch is ready."""

    def __init__(self, min_samples_for_retrain: int = 100) -> None:
        self.min_samples = min_samples_for_retrain
        self._buffer: list[DeploymentOutcome] = []

    def record(self, outcome: DeploymentOutcome) -> None:
        self._buffer.append(outcome)
        logger.info(
            "Outcome recorded",
            extra={
                "deployment_id": outcome.deployment_id,
                "outcome": outcome.outcome,
                "buffer_size": len(self._buffer),
            },
        )

    def ready_for_retrain(self) -> bool:
        return len(self._buffer) >= self.min_samples

    def drain(self) -> list[DeploymentOutcome]:
        batch, self._buffer = self._buffer, []
        return batch


class OnlineLearner:
    """
    Continuously updates the RL agent after each deployment outcome.
    Also triggers supervised retraining when enough samples accumulate.
    """

    def __init__(
        self,
        rl_agent: RLAgent,
        classifier: DeploymentClassifier,
        collector: FeedbackCollector,
        retrain_interval_hours: int = 24,
    ) -> None:
        self.rl_agent = rl_agent
        self.classifier = classifier
        self.collector = collector
        self.retrain_interval_hours = retrain_interval_hours
        self._last_retrain: datetime | None = None
        self._retrain_count: int = 0

    def process_outcome(self, outcome: DeploymentOutcome) -> None:
        self.collector.record(outcome)
        self._update_rl(outcome)

        if self.collector.ready_for_retrain():
            self._retrain_classifier()

    def _update_rl(self, outcome: DeploymentOutcome) -> None:
        import numpy as np
        state = self._metrics_to_state(outcome.pre_deploy_metrics)
        next_state = self._metrics_to_state(outcome.post_deploy_metrics)
        reward = RLAgent.compute_reward(outcome.outcome, outcome.rollback_triggered)
        done = outcome.outcome in ("failed", "success")

        td_error = self.rl_agent.learn(state, outcome.ai_action_taken, reward, next_state, done)
        logger.debug(
            "RL updated",
            extra={
                "deployment_id": outcome.deployment_id,
                "reward": reward,
                "td_error": td_error,
            },
        )

    def _retrain_classifier(self) -> None:
        batch = self.collector.drain()
        records = [
            {
                "pre_deploy_metrics": o.pre_deploy_metrics,
                "outcome": o.outcome,
            }
            for o in batch
        ]
        X, y = build_training_dataset(records)
        self.classifier.fit(X, y)
        self._last_retrain = datetime.utcnow()
        logger.info("Classifier retrained", extra={"samples": len(batch)})

    @staticmethod
    def _metrics_to_state(metrics: dict[str, float]):
        import numpy as np
        keys = [
            "error_rate", "p50_latency_ms", "p99_latency_ms",
            "cpu_usage", "memory_usage", "request_rate",
            "db_query_latency_ms", "cache_hit_rate",
        ]
        return np.array([metrics.get(k, 0.0) for k in keys], dtype=np.float32)

