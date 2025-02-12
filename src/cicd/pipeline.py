"""CI/CD pipeline orchestration — triggers build, test, and deployment stages."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class PipelineStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    AWAITING_APPROVAL = "awaiting_approval"


@dataclass
class PipelineRun:
    run_id: str
    commit_sha: str
    branch: str
    author: str
    triggered_at: datetime
    status: PipelineStatus = PipelineStatus.PENDING
    stages_completed: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in (
            PipelineStatus.SUCCESS,
            PipelineStatus.FAILED,
            PipelineStatus.CANCELLED,
        )


class PipelineOrchestrator:
    """Drives build → test → AI-gate → deploy stages."""

    STAGES = ["checkout", "build", "unit_test", "integration_test", "ai_gate", "deploy"]

    def __init__(self, config: dict[str, Any], ai_gate_fn: Any = None) -> None:
        self.config = config
        self.ai_gate_fn = ai_gate_fn
        self._runs: dict[str, PipelineRun] = {}

    def start(self, run: PipelineRun) -> PipelineRun:
        run.status = PipelineStatus.RUNNING
        self._runs[run.run_id] = run
        logger.info("Pipeline started", extra={"run_id": run.run_id, "branch": run.branch})
        return run

    def record_stage(self, run_id: str, stage: str, *, passed: bool) -> None:
        run = self._runs[run_id]
        if passed:
            run.stages_completed.append(stage)
            logger.info("Stage passed", extra={"run_id": run_id, "stage": stage})
        else:
            run.status = PipelineStatus.FAILED
            logger.error("Stage failed", extra={"run_id": run_id, "stage": stage})

    def request_ai_approval(self, run_id: str, metrics: dict[str, float]) -> bool:
        """Call the AI decision engine gate; return True if deployment is approved."""
        run = self._runs[run_id]
        if self.ai_gate_fn is None:
            logger.warning("No AI gate configured — auto-approving")
            return True

        approved, confidence, reason = self.ai_gate_fn(metrics)
        run.metadata["ai_confidence"] = confidence
        run.metadata["ai_reason"] = reason

        if approved:
            run.stages_completed.append("ai_gate")
            logger.info("AI gate approved", extra={"run_id": run_id, "confidence": confidence})
        else:
            run.status = PipelineStatus.AWAITING_APPROVAL
            logger.warning(
                "AI gate rejected deployment",
                extra={"run_id": run_id, "confidence": confidence, "reason": reason},
            )
        return approved

    def complete(self, run_id: str) -> PipelineRun:
        run = self._runs[run_id]
        run.status = PipelineStatus.SUCCESS
        logger.info("Pipeline completed", extra={"run_id": run_id})
        return run

    def get_run(self, run_id: str) -> PipelineRun | None:
        return self._runs.get(run_id)


class GitHubActionsClient:
    """Thin wrapper around the GitHub Actions REST API."""

    def __init__(self, token: str, owner: str, repo: str) -> None:
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }
        self._base = f"https://api.github.com/repos/{owner}/{repo}"

    def trigger_workflow(self, workflow_id: str, ref: str, inputs: dict) -> dict:
        with httpx.Client() as client:
            resp = client.post(
                f"{self._base}/actions/workflows/{workflow_id}/dispatches",
                headers=self._headers,
                json={"ref": ref, "inputs": inputs},
            )
            resp.raise_for_status()
            return {"triggered": True, "workflow": workflow_id, "ref": ref}

    def get_workflow_run(self, run_id: int) -> dict:
        with httpx.Client() as client:
            resp = client.get(
                f"{self._base}/actions/runs/{run_id}",
                headers=self._headers,
            )
            resp.raise_for_status()
            return resp.json()

    def list_recent_runs(self, workflow_id: str, limit: int = 10) -> list[dict]:
        with httpx.Client() as client:
            resp = client.get(
                f"{self._base}/actions/workflows/{workflow_id}/runs",
                headers=self._headers,
                params={"per_page": limit},
            )
            resp.raise_for_status()
            return resp.json().get("workflow_runs", [])

