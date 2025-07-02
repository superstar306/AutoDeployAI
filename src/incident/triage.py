"""AI-powered incident triage — classifies root cause and recommends remediation."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from .detector import Incident, IncidentCategory, IncidentSeverity

logger = logging.getLogger(__name__)


@dataclass
class TriageResult:
    incident_id: str
    predicted_category: IncidentCategory
    confidence: float
    suggested_remediations: list[str]
    escalate_to_human: bool
    priority_score: float


REMEDIATION_MAP: dict[IncidentCategory, list[str]] = {
    IncidentCategory.APPLICATION_ERROR: [
        "Check recent deployments and consider rollback",
        "Review application logs for stack traces",
        "Inspect feature flags for unexpected changes",
    ],
    IncidentCategory.INFRASTRUCTURE: [
        "Scale out deployment replicas",
        "Check node resource pressure and evict low-priority pods",
        "Review HPA (HorizontalPodAutoscaler) configuration",
    ],
    IncidentCategory.NETWORK: [
        "Inspect Kubernetes network policies",
        "Check service mesh (Istio/Linkerd) configuration",
        "Verify DNS resolution within cluster",
    ],
    IncidentCategory.DATABASE: [
        "Review slow query log for long-running queries",
        "Check connection pool exhaustion",
        "Inspect index usage with EXPLAIN ANALYZE",
    ],
    IncidentCategory.DEPLOYMENT: [
        "Trigger automatic rollback via CI/CD pipeline",
        "Review deployment diff against previous version",
        "Check liveness/readiness probe failures",
    ],
    IncidentCategory.UNKNOWN: [
        "Escalate to on-call engineer for manual investigation",
    ],
}


class IncidentTriageClassifier:
    """
    Multi-class classifier mapping metric signals → IncidentCategory.
    Trained on historical incidents with labeled root causes.
    """

    FEATURE_KEYS = [
        "error_rate", "p99_latency_ms", "cpu_usage", "memory_usage",
        "request_rate", "db_query_latency_ms", "cache_hit_rate",
    ]

    def __init__(self) -> None:
        self._clf = RandomForestClassifier(n_estimators=200, random_state=42)
        self._le = LabelEncoder()
        self._fitted = False

    def fit(self, incidents: list[dict[str, Any]]) -> None:
        X, y = [], []
        for inc in incidents:
            metrics = inc.get("metrics", {})
            X.append([float(metrics.get(k, 0.0)) for k in self.FEATURE_KEYS])
            y.append(inc["category"])
        if not X:
            return
        X_arr = np.array(X, dtype=np.float32)
        y_enc = self._le.fit_transform(y)
        self._clf.fit(X_arr, y_enc)
        self._fitted = True

    def predict(self, metrics: dict[str, float]) -> tuple[IncidentCategory, float]:
        if not self._fitted:
            return IncidentCategory.UNKNOWN, 0.0
        x = np.array([[float(metrics.get(k, 0.0)) for k in self.FEATURE_KEYS]])
        probas = self._clf.predict_proba(x)[0]
        idx = int(np.argmax(probas))
        label = self._le.inverse_transform([idx])[0]
        return IncidentCategory(label), float(probas[idx])


class IncidentTriageEngine:
    def __init__(self, classifier: IncidentTriageClassifier, escalation_threshold: float = 0.6) -> None:
        self.classifier = classifier
        self.escalation_threshold = escalation_threshold

    def triage(self, incident: Incident) -> TriageResult:
        signal_metrics: dict[str, float] = {}
        for sig in incident.signals:
            if isinstance(sig.get("metrics"), dict):
                signal_metrics.update(sig["metrics"])

        predicted_category, confidence = self.classifier.predict(signal_metrics)
        remediations = REMEDIATION_MAP.get(predicted_category, REMEDIATION_MAP[IncidentCategory.UNKNOWN])

        priority_score = self._compute_priority(incident, confidence)
        escalate = confidence < self.escalation_threshold or incident.severity in (
            IncidentSeverity.P1, IncidentSeverity.P2
        )

        result = TriageResult(
            incident_id=incident.incident_id,
            predicted_category=predicted_category,
            confidence=confidence,
            suggested_remediations=remediations,
            escalate_to_human=escalate,
            priority_score=priority_score,
        )

        logger.info(
            "Triage complete",
            extra={
                "incident_id": incident.incident_id,
                "category": predicted_category,
                "confidence": confidence,
                "escalate": escalate,
            },
        )
        return result

    def _compute_priority(self, incident: Incident, confidence: float) -> float:
        severity_weight = {"P1": 1.0, "P2": 0.75, "P3": 0.5, "P4": 0.25}
        return severity_weight.get(incident.severity.value, 0.5) * (0.5 + 0.5 * confidence)
