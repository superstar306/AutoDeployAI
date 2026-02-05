"""Audit logging for all deployment, rollback, and admin actions."""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import structlog

audit_logger = structlog.get_logger("audit")


@dataclass
class AuditEvent:
    event_id: str
    event_type: str
    actor_id: str
    actor_username: str
    resource_type: str
    resource_id: str
    action: str
    outcome: str  # "success" | "failure" | "denied"
    timestamp: datetime
    details: dict[str, Any]
    ip_address: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


class AuditLogger:
    """
    Records all security-relevant events to structured logs and an append-only store.
    """

    AUDITED_ACTIONS = {
        "deploy", "rollback", "scale", "model_update",
        "permission_grant", "permission_revoke", "config_change",
        "incident_resolve", "alert_silence",
    }

    def __init__(self, store: Any | None = None) -> None:
        self._store = store

    def log(
        self,
        event_type: str,
        actor_id: str,
        actor_username: str,
        resource_type: str,
        resource_id: str,
        action: str,
        outcome: str,
        details: dict[str, Any] | None = None,
        ip_address: str | None = None,
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            actor_id=actor_id,
            actor_username=actor_username,
            resource_type=resource_type,
            resource_id=resource_id,
            action=action,
            outcome=outcome,
            timestamp=datetime.utcnow(),
            details=details or {},
            ip_address=ip_address,
        )

        audit_logger.info(
            "audit_event",
            **{k: v for k, v in event.to_dict().items() if k != "details"},
            details_json=json.dumps(event.details),
        )

        if self._store:
            self._store.append(event.to_dict())

        return event

    def log_deployment(self, actor_id: str, username: str, app: str, image: str, env: str, outcome: str) -> AuditEvent:
        return self.log(
            event_type="deployment",
            actor_id=actor_id,
            actor_username=username,
            resource_type="deployment",
            resource_id=f"{app}/{env}",
            action="deploy",
            outcome=outcome,
            details={"app": app, "image": image, "environment": env},
        )

    def log_rollback(self, actor_id: str, username: str, app: str, env: str, reason: str, outcome: str) -> AuditEvent:
        return self.log(
            event_type="rollback",
            actor_id=actor_id,
            actor_username=username,
            resource_type="deployment",
            resource_id=f"{app}/{env}",
            action="rollback",
            outcome=outcome,
            details={"app": app, "environment": env, "reason": reason},
        )
