"""Metrics collection from Prometheus for the AI decision engine."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class PrometheusCollector:
    """Queries Prometheus for pre-deployment and post-deployment metrics."""

    def __init__(self, prometheus_url: str, timeout: float = 10.0) -> None:
        self._url = prometheus_url.rstrip("/")
        self._timeout = timeout

    def query(self, promql: str) -> float | None:
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.get(
                    f"{self._url}/api/v1/query",
                    params={"query": promql},
                )
                resp.raise_for_status()
                data = resp.json()
                results = data.get("data", {}).get("result", [])
                if results:
                    return float(results[0]["value"][1])
        except Exception as exc:
            logger.warning("Prometheus query failed", extra={"query": promql, "error": str(exc)})
        return None

    def query_range(
        self,
        promql: str,
        start: datetime,
        end: datetime,
        step: str = "1m",
    ) -> list[tuple[datetime, float]]:
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.get(
                    f"{self._url}/api/v1/query_range",
                    params={
                        "query": promql,
                        "start": start.timestamp(),
                        "end": end.timestamp(),
                        "step": step,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                results = data.get("data", {}).get("result", [])
                if results:
                    return [
                        (datetime.fromtimestamp(float(t)), float(v))
                        for t, v in results[0]["values"]
                    ]
        except Exception as exc:
            logger.warning("Prometheus range query failed", extra={"error": str(exc)})
        return []

    def collect_deployment_metrics(
        self, app: str, namespace: str, window_minutes: int = 5
    ) -> dict[str, float]:
        label = f'app="{app}",namespace="{namespace}"'
        metrics: dict[str, float] = {}

        queries = {
            "error_rate": f'rate(http_requests_total{{{label},status=~"5.."}}[{window_minutes}m]) / rate(http_requests_total{{{label}}}[{window_minutes}m]) * 100',
            "request_rate": f'rate(http_requests_total{{{label}}}[{window_minutes}m])',
            "p50_latency_ms": f'histogram_quantile(0.50, rate(http_request_duration_seconds_bucket{{{label}}}[{window_minutes}m])) * 1000',
            "p99_latency_ms": f'histogram_quantile(0.99, rate(http_request_duration_seconds_bucket{{{label}}}[{window_minutes}m])) * 1000',
            "cpu_usage": f'rate(container_cpu_usage_seconds_total{{{label}}}[{window_minutes}m]) * 100',
            "memory_usage": f'container_memory_working_set_bytes{{{label}}} / container_spec_memory_limit_bytes{{{label}}} * 100',
        }

        for name, promql in queries.items():
            value = self.query(promql)
            if value is not None:
                metrics[name] = value

        return metrics


class MetricsAggregator:
    """Aggregates short-window metrics into deployment feature vectors."""

    def __init__(self, collector: PrometheusCollector) -> None:
        self.collector = collector

    def get_pre_deploy_snapshot(self, app: str, namespace: str) -> dict[str, float]:
        return self.collector.collect_deployment_metrics(app, namespace, window_minutes=15)

    def get_post_deploy_snapshot(self, app: str, namespace: str) -> dict[str, float]:
        return self.collector.collect_deployment_metrics(app, namespace, window_minutes=5)

    def is_healthy(self, metrics: dict[str, float], thresholds: dict[str, float]) -> bool:
        for metric, threshold in thresholds.items():
            if metrics.get(metric, 0.0) > threshold:
                return False
        return True
