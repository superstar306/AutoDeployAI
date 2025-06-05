"""Tests for the monitoring and alert management layer."""
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from src.monitoring.alert_manager import AlertManager, AlertRule, AlertSeverity, Alert


class TestAlertRule:
    def test_fires_after_duration(self):
        rule = AlertRule("HighCPU", "cpu_usage", 85.0, AlertSeverity.HIGH, for_seconds=0)
        now = datetime.utcnow()
        assert rule.evaluate(90.0, now) is True
        assert rule.evaluate(70.0, now) is False

    def test_does_not_fire_before_duration(self):
        from datetime import timedelta
        rule = AlertRule("HighCPU", "cpu_usage", 85.0, AlertSeverity.HIGH, for_seconds=120)
        t0 = datetime(2025, 6, 1, 12, 0, 0)
        assert rule.evaluate(90.0, t0) is False
        assert rule.evaluate(90.0, t0 + timedelta(seconds=60)) is False
        assert rule.evaluate(90.0, t0 + timedelta(seconds=130)) is True

    def test_resets_pending_on_recovery(self):
        from datetime import timedelta
        rule = AlertRule("HighCPU", "cpu_usage", 85.0, AlertSeverity.HIGH, for_seconds=0)
        t0 = datetime(2025, 6, 1, 12, 0, 0)
        rule.evaluate(90.0, t0)
        rule.evaluate(70.0, t0)  # recovery
        assert rule._pending_since is None


class TestAlertManager:
    def test_fires_new_alerts(self):
        fired = []
        manager = AlertManager(notifiers=[fired.append])
        metrics = {
            "error_rate": 10.0,
            "p99_latency_ms": 100,
            "cpu_usage": 30,
            "memory_usage": 30,
            "cache_hit_rate": 0.9,
        }
        for rule in manager._rules:
            rule.for_seconds = 0  # instant firing for tests
        alerts = manager.evaluate_all(metrics, app="myapp", namespace="default")
        assert len(alerts) >= 1
        assert any(a.name == "HighErrorRate" for a in alerts)

    def test_deduplicates_alerts(self):
        manager = AlertManager()
        for rule in manager._rules:
            rule.for_seconds = 0
        metrics = {"error_rate": 10.0, "p99_latency_ms": 100, "cpu_usage": 30, "memory_usage": 30, "cache_hit_rate": 0.9}
        manager.evaluate_all(metrics, "app", "ns")
        second_batch = manager.evaluate_all(metrics, "app", "ns")
        assert len(second_batch) == 0
