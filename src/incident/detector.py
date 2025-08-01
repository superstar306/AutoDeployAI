"""Incident detection — correlates alerts and metrics into incident signals."""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class IncidentCategory(str, Enum):
    APPLICATION_ERROR = "application_error"
    INFRASTRUCTURE = "infrastructure"
    NETWORK = "network"
    DATABASE = "database"
    DEPLOYMENT = "deployment"
    UNKNOWN = "unknown"


class IncidentSeverity(str, Enum):
    P1 = "P1"  # service down
    P2 = "P2"  # major degradation
    P3 = "P3"  # minor degradation
    P4 = "P4"  # informational


@dataclass
class Incident:
    incident_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    category: IncidentCategory = IncidentCategory.UNKNOWN
    severity: IncidentSeverity = IncidentSeverity.P3
    app: str = ""
    namespace: str = ""
    detected_at: datetime = field(default_factory=datetime.utcnow)
    resolved_at: datetime | None = None
    signals: list[dict[str, Any]] = field(default_factory=list)
    root_cause: str | None = None
    remediation_taken: str | None = None


class IncidentDetector:
    """
    Converts alert firings and metric anomalies into structured Incident objects.
    Uses heuristic rules; ML classification is in the triage module.
    """

    CLASSIFICATION_RULES: list[dict[str, Any]] = [
        {
            "metrics": ["error_rate"],
            "thresholds": {"error_rate": 5.0},
            "category": IncidentCategory.APPLICATION_ERROR,
            "severity": IncidentSeverity.P2,
            "title_template": "High application error rate: {error_rate:.1f}%",
        },
        {
            "metrics": ["cpu_usage"],
            "thresholds": {"cpu_usage": 95.0},
            "category": IncidentCategory.INFRASTRUCTURE,
            "severity": IncidentSeverity.P2,
            "title_template": "CPU saturation: {cpu_usage:.1f}%",
        },
        {
            "metrics": ["memory_usage"],
            "thresholds": {"memory_usage": 95.0},
            "category": IncidentCategory.INFRASTRUCTURE,
            "severity": IncidentSeverity.P2,
            "title_template": "Memory saturation: {memory_usage:.1f}%",
        },
        {
            "metrics": ["p99_latency_ms"],
            "thresholds": {"p99_latency_ms": 1000},
            "category": IncidentCategory.APPLICATION_ERROR,
            "severity": IncidentSeverity.P3,
            "title_template": "High latency: p99={p99_latency_ms:.0f}ms",
        },
        {
            "metrics": ["db_query_latency_ms"],
            "thresholds": {"db_query_latency_ms": 500},
            "category": IncidentCategory.DATABASE,
            "severity": IncidentSeverity.P3,
            "title_template": "Slow database queries: {db_query_latency_ms:.0f}ms",
        },
    ]

    def detect(
        self, metrics: dict[str, float], app: str, namespace: str
    ) -> list[Incident]:
        incidents = []
        for rule in self.CLASSIFICATION_RULES:
            if self._rule_matches(rule, metrics):
                title = rule["title_template"].format(**metrics)
                incident = Incident(
                    title=title,
                    category=rule["category"],
                    severity=rule["severity"],
                    app=app,
                    namespace=namespace,
                    signals=[{"metrics": metrics, "rule": rule["title_template"]}],
                )
                incidents.append(incident)
                logger.warning(
                    "Incident detected",
                    extra={
                        "incident_id": incident.incident_id,
                        "title": incident.title,
                        "severity": incident.severity,
                    },
                )
        return incidents

    def _rule_matches(self, rule: dict, metrics: dict[str, float]) -> bool:
        for metric, threshold in rule["thresholds"].items():
            value = metrics.get(metric)
            if value is None or value <= threshold:
                return False
        return True
