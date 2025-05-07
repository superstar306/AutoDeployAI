"""Alert rule evaluation and notification routing."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class Alert:
    alert_id: str
    name: str
    severity: AlertSeverity
    metric: str
    value: float
    threshold: float
    app: str
    namespace: str
    fired_at: datetime
    resolved_at: datetime | None = None
    annotations: dict[str, str] | None = None

    @property
    def is_active(self) -> bool:
        return self.resolved_at is None

    @property
    def duration_seconds(self) -> float | None:
        if self.resolved_at:
            return (self.resolved_at - self.fired_at).total_seconds()
        return None


class AlertRule:
    def __init__(
        self,
        name: str,
        metric: str,
        threshold: float,
        severity: AlertSeverity,
        for_seconds: int = 60,
        comparison: str = "gt",
    ) -> None:
        self.name = name
        self.metric = metric
        self.threshold = threshold
        self.severity = severity
        self.for_seconds = for_seconds
        self.comparison = comparison
        self._pending_since: datetime | None = None

    def evaluate(self, value: float, now: datetime) -> bool:
        triggered = self._compare(value, self.threshold)
        if triggered:
            if self._pending_since is None:
                self._pending_since = now
            elapsed = (now - self._pending_since).total_seconds()
            return elapsed >= self.for_seconds
        else:
            self._pending_since = None
            return False

    def _compare(self, value: float, threshold: float) -> bool:
        if self.comparison == "gt":
            return value > threshold
        elif self.comparison == "lt":
            return value < threshold
        elif self.comparison == "gte":
            return value >= threshold
        return False


class AlertManager:
    """Evaluates alert rules against live metrics and routes notifications."""

    DEFAULT_RULES: list[dict] = [
        {"name": "HighErrorRate",    "metric": "error_rate",      "threshold": 2.0,  "severity": AlertSeverity.CRITICAL},
        {"name": "HighP99Latency",   "metric": "p99_latency_ms",  "threshold": 500,  "severity": AlertSeverity.HIGH},
        {"name": "HighCPU",          "metric": "cpu_usage",       "threshold": 85.0, "severity": AlertSeverity.HIGH},
        {"name": "HighMemory",       "metric": "memory_usage",    "threshold": 90.0, "severity": AlertSeverity.HIGH},
        {"name": "LowCacheHitRate",  "metric": "cache_hit_rate",  "threshold": 0.5,  "severity": AlertSeverity.MEDIUM, "comparison": "lt"},
    ]

    def __init__(self, notifiers: list[Callable[[Alert], None]] | None = None) -> None:
        self._rules: list[AlertRule] = [AlertRule(**r) for r in self.DEFAULT_RULES]
        self._active: dict[str, Alert] = {}
        self._notifiers = notifiers or []

    def add_rule(self, rule: AlertRule) -> None:
        self._rules.append(rule)

    def evaluate_all(
        self, metrics: dict[str, float], app: str, namespace: str
    ) -> list[Alert]:
        now = datetime.utcnow()
        new_alerts = []
        for rule in self._rules:
            value = metrics.get(rule.metric, 0.0)
            if rule.evaluate(value, now):
                key = f"{app}:{namespace}:{rule.name}"
                if key not in self._active:
                    import uuid
                    alert = Alert(
                        alert_id=str(uuid.uuid4()),
                        name=rule.name,
                        severity=rule.severity,
                        metric=rule.metric,
                        value=value,
                        threshold=rule.threshold,
                        app=app,
                        namespace=namespace,
                        fired_at=now,
                    )
                    self._active[key] = alert
                    new_alerts.append(alert)
                    self._notify(alert)
        return new_alerts

    def resolve(self, app: str, namespace: str, rule_name: str) -> None:
        key = f"{app}:{namespace}:{rule_name}"
        if key in self._active:
            self._active[key].resolved_at = datetime.utcnow()
            del self._active[key]

    def _notify(self, alert: Alert) -> None:
        for notifier in self._notifiers:
            try:
                notifier(alert)
            except Exception as exc:
                logger.error("Notifier failed", extra={"error": str(exc)})
