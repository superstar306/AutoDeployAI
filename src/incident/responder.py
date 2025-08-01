"""Automated incident responder — executes remediation actions."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from .detector import Incident, IncidentCategory, IncidentSeverity
from .triage import TriageResult

logger = logging.getLogger(__name__)


@dataclass
class RemediationAction:
    action_type: str
    parameters: dict[str, Any]
    executed_at: datetime | None = None
    success: bool | None = None
    error: str | None = None


class IncidentResponder:
    """
    Executes automated remediation based on triage results.
    High-severity or low-confidence incidents are escalated to humans.
    """

    def __init__(
        self,
        rollback_fn: Callable | None = None,
        scale_fn: Callable | None = None,
        notifier_fn: Callable | None = None,
    ) -> None:
        self._rollback = rollback_fn
        self._scale = scale_fn
        self._notify = notifier_fn

    def respond(
        self, incident: Incident, triage: TriageResult
    ) -> list[RemediationAction]:
        actions: list[RemediationAction] = []

        if triage.escalate_to_human:
            actions.append(self._escalate(incident, triage))
            return actions

        if triage.predicted_category == IncidentCategory.DEPLOYMENT:
            actions.append(self._trigger_rollback(incident))
        elif triage.predicted_category == IncidentCategory.INFRASTRUCTURE:
            actions.append(self._scale_out(incident))
        else:
            actions.append(self._escalate(incident, triage))

        return actions

    def _trigger_rollback(self, incident: Incident) -> RemediationAction:
        action = RemediationAction(
            action_type="rollback",
            parameters={"app": incident.app, "namespace": incident.namespace},
        )
        try:
            if self._rollback:
                self._rollback(app=incident.app, namespace=incident.namespace)
            action.executed_at = datetime.utcnow()
            action.success = True
            logger.info("Rollback triggered", extra={"incident_id": incident.incident_id})
        except Exception as exc:
            action.success = False
            action.error = str(exc)
            logger.error("Rollback failed", extra={"error": str(exc)})
        return action

    def _scale_out(self, incident: Incident) -> RemediationAction:
        action = RemediationAction(
            action_type="scale_out",
            parameters={"app": incident.app, "namespace": incident.namespace, "replicas_delta": 2},
        )
        try:
            if self._scale:
                self._scale(
                    app=incident.app,
                    namespace=incident.namespace,
                    replicas_delta=2,
                )
            action.executed_at = datetime.utcnow()
            action.success = True
            logger.info("Scaled out", extra={"incident_id": incident.incident_id})
        except Exception as exc:
            action.success = False
            action.error = str(exc)
        return action

    def _escalate(self, incident: Incident, triage: TriageResult) -> RemediationAction:
        action = RemediationAction(
            action_type="escalate",
            parameters={
                "incident_id": incident.incident_id,
                "severity": incident.severity,
                "category": triage.predicted_category,
                "confidence": triage.confidence,
                "remediations": triage.suggested_remediations,
            },
        )
        try:
            if self._notify:
                self._notify(incident=incident, triage=triage)
            action.executed_at = datetime.utcnow()
            action.success = True
        except Exception as exc:
            action.success = False
            action.error = str(exc)
        return action
