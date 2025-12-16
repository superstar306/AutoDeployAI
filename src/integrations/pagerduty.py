"""PagerDuty Events API v2 integration for incident escalation."""
from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

EVENTS_API_URL = "https://events.pagerduty.com/v2/enqueue"

SEVERITY_MAP = {
    "P1": "critical",
    "P2": "error",
    "P3": "warning",
    "P4": "info",
}


class PagerDutyClient:
    def __init__(self, routing_key: str) -> None:
        self._routing_key = routing_key

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def trigger(
        self,
        summary: str,
        severity: str,
        source: str,
        dedup_key: str | None = None,
        custom_details: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "routing_key": self._routing_key,
            "event_action": "trigger",
            "payload": {
                "summary": summary,
                "severity": severity,
                "source": source,
                "custom_details": custom_details or {},
            },
        }
        if dedup_key:
            payload["dedup_key"] = dedup_key

        with httpx.Client(timeout=10) as client:
            resp = client.post(EVENTS_API_URL, json=payload)
            resp.raise_for_status()
            return resp.json().get("dedup_key", "")

    def resolve(self, dedup_key: str) -> None:
        payload = {
            "routing_key": self._routing_key,
            "dedup_key": dedup_key,
            "event_action": "resolve",
        }
        with httpx.Client(timeout=10) as client:
            resp = client.post(EVENTS_API_URL, json=payload)
            resp.raise_for_status()

    def escalate_incident(
        self,
        incident_id: str,
        title: str,
        severity_label: str,
        app: str,
        details: dict[str, Any],
    ) -> str:
        pd_severity = SEVERITY_MAP.get(severity_label, "warning")
        return self.trigger(
            summary=f"[AutoDeployAI] {title}",
            severity=pd_severity,
            source=f"autodeployai/{app}",
            dedup_key=f"autodeployai-{incident_id}",
            custom_details={"incident_id": incident_id, "app": app, **details},
        )
