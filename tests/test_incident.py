"""Tests for incident detection and triage."""
import pytest
from src.incident.detector import IncidentDetector, IncidentCategory, IncidentSeverity
from src.incident.triage import IncidentTriageClassifier, IncidentTriageEngine


class TestIncidentDetector:
    def setup_method(self):
        self.detector = IncidentDetector()

    def test_detects_high_error_rate(self):
        metrics = {"error_rate": 8.0, "p99_latency_ms": 100, "cpu_usage": 30, "memory_usage": 40, "db_query_latency_ms": 50}
        incidents = self.detector.detect(metrics, "myapp", "default")
        assert any(i.category == IncidentCategory.APPLICATION_ERROR for i in incidents)

    def test_detects_cpu_saturation(self):
        metrics = {"cpu_usage": 96.0, "error_rate": 0.1, "memory_usage": 40, "p99_latency_ms": 100, "db_query_latency_ms": 50}
        incidents = self.detector.detect(metrics, "myapp", "default")
        assert any(i.category == IncidentCategory.INFRASTRUCTURE for i in incidents)

    def test_no_incident_on_healthy_metrics(self):
        metrics = {"error_rate": 0.1, "p99_latency_ms": 50, "cpu_usage": 25, "memory_usage": 40, "db_query_latency_ms": 20}
        incidents = self.detector.detect(metrics, "myapp", "default")
        assert len(incidents) == 0


class TestIncidentTriage:
    def test_predicts_unknown_when_unfitted(self):
        clf = IncidentTriageClassifier()
        engine = IncidentTriageEngine(clf)
        from src.incident.detector import Incident
        incident = Incident(app="app", namespace="ns", signals=[{"metrics": {"error_rate": 5.0}}])
        result = engine.triage(incident)
        assert result.predicted_category == IncidentCategory.UNKNOWN

    def test_triage_provides_remediations(self):
        from src.incident.triage import REMEDIATION_MAP
        for cat in IncidentCategory:
            assert cat in REMEDIATION_MAP or cat == IncidentCategory.UNKNOWN
