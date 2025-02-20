"""Deployment executor — applies manifests and manages rollbacks."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class DeploymentState(str, Enum):
    IN_PROGRESS = "in_progress"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


@dataclass
class DeploymentRecord:
    deployment_id: str
    app_name: str
    image_tag: str
    namespace: str
    deployed_at: datetime
    deployed_by: str
    state: DeploymentState = DeploymentState.IN_PROGRESS
    previous_image_tag: str | None = None
    rollback_reason: str | None = None


class DeploymentExecutor:
    """Applies Kubernetes deployments and monitors their health window."""

    def __init__(self, k8s_client: Any, config: dict[str, Any]) -> None:
        self.k8s = k8s_client
        self.rollback_window = config.get("rollback_window_minutes", 15) * 60
        self.health_retries = config.get("health_check_retries", 5)
        self.health_interval = config.get("health_check_interval_seconds", 30)

    def deploy(self, record: DeploymentRecord) -> DeploymentRecord:
        logger.info(
            "Deploying",
            extra={
                "app": record.app_name,
                "image": record.image_tag,
                "namespace": record.namespace,
            },
        )
        self.k8s.patch_deployment_image(
            namespace=record.namespace,
            name=record.app_name,
            image=record.image_tag,
        )
        return record

    def wait_for_rollout(self, record: DeploymentRecord) -> bool:
        for attempt in range(1, self.health_retries + 1):
            ready = self.k8s.is_deployment_ready(
                namespace=record.namespace,
                name=record.app_name,
            )
            if ready:
                logger.info("Rollout complete", extra={"deployment_id": record.deployment_id})
                record.state = DeploymentState.HEALTHY
                return True
            logger.debug(
                "Waiting for rollout",
                extra={"attempt": attempt, "deployment_id": record.deployment_id},
            )
            time.sleep(self.health_interval)

        record.state = DeploymentState.FAILED
        return False

    def rollback(self, record: DeploymentRecord, reason: str) -> DeploymentRecord:
        if record.previous_image_tag is None:
            raise ValueError(f"No previous image tag to roll back to for {record.app_name}")

        logger.warning(
            "Rolling back deployment",
            extra={
                "deployment_id": record.deployment_id,
                "from": record.image_tag,
                "to": record.previous_image_tag,
                "reason": reason,
            },
        )
        self.k8s.patch_deployment_image(
            namespace=record.namespace,
            name=record.app_name,
            image=record.previous_image_tag,
        )
        record.state = DeploymentState.ROLLED_BACK
        record.rollback_reason = reason
        return record

    def monitor_health_window(
        self,
        record: DeploymentRecord,
        metrics_fn: Any,
        thresholds: dict[str, float],
    ) -> bool:
        """Monitor for rollback_window seconds; return False if breach detected."""
        deadline = time.monotonic() + self.rollback_window
        while time.monotonic() < deadline:
            metrics = metrics_fn(record.app_name, record.namespace)
            for metric, threshold in thresholds.items():
                value = metrics.get(metric, 0.0)
                if value > threshold:
                    logger.error(
                        "Health threshold breached",
                        extra={"metric": metric, "value": value, "threshold": threshold},
                    )
                    return False
            time.sleep(30)
        return True
