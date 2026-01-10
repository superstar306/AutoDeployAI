"""Slack notification integration for deployment events and incidents."""
from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class SlackNotifier:
    def __init__(self, webhook_url: str, channel: str = "#deployments") -> None:
        self._webhook = webhook_url
        self._channel = channel

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def send(self, message: str, blocks: list[dict] | None = None) -> None:
        payload: dict[str, Any] = {"channel": self._channel, "text": message}
        if blocks:
            payload["blocks"] = blocks
        with httpx.Client(timeout=10) as client:
            resp = client.post(self._webhook, json=payload)
            resp.raise_for_status()

    def deployment_started(self, app: str, image_tag: str, env: str, actor: str) -> None:
        self.send(
            f"Deployment started: {app}:{image_tag} → {env}",
            blocks=[
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f":rocket: *Deployment Started*\n"
                            f"App: `{app}`  |  Image: `{image_tag}`  |  Env: `{env}`\n"
                            f"Triggered by: {actor}"
                        ),
                    },
                }
            ],
        )

    def deployment_succeeded(self, app: str, image_tag: str, env: str, confidence: float) -> None:
        self.send(
            f":white_check_mark: Deployment succeeded: {app}:{image_tag} → {env}",
            blocks=[
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f":white_check_mark: *Deployment Succeeded*\n"
                            f"App: `{app}`  |  Env: `{env}`\n"
                            f"AI confidence: `{confidence:.0%}`"
                        ),
                    },
                }
            ],
        )

    def deployment_rolled_back(self, app: str, env: str, reason: str) -> None:
        self.send(
            f":warning: Rollback triggered: {app} in {env}",
            blocks=[
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f":warning: *Rollback Triggered*\n"
                            f"App: `{app}`  |  Env: `{env}`\n"
                            f"Reason: {reason}"
                        ),
                    },
                }
            ],
        )

    def incident_escalated(self, incident_id: str, title: str, severity: str, remediations: list[str]) -> None:
        steps = "\n".join(f"• {r}" for r in remediations[:3])
        self.send(
            f":fire: Incident {severity}: {title}",
            blocks=[
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f":fire: *Incident {severity}*\n"
                            f"ID: `{incident_id}`\n"
                            f"{title}\n\n"
                            f"*Suggested remediations:*\n{steps}"
                        ),
                    },
                }
            ],
        )
