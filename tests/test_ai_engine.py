"""Tests for the AI Decision Engine."""
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from src.ai_engine.decision_engine import DeploymentDecisionEngine, DecisionResult
from src.ai_engine.ml_models import DeploymentClassifier, build_training_dataset
from src.ai_engine.reinforcement_learning import RLAgent, ACTION_DEPLOY, ACTION_ROLLBACK


@pytest.fixture
def healthy_metrics():
    return {
        "error_rate": 0.1,
        "p50_latency_ms": 45.0,
        "p99_latency_ms": 180.0,
        "cpu_usage": 35.0,
        "memory_usage": 55.0,
        "request_rate": 120.0,
        "db_query_latency_ms": 12.0,
        "cache_hit_rate": 0.92,
    }


@pytest.fixture
def degraded_metrics():
    return {
        "error_rate": 8.5,
        "p50_latency_ms": 400.0,
        "p99_latency_ms": 1200.0,
        "cpu_usage": 94.0,
        "memory_usage": 91.0,
        "request_rate": 85.0,
        "db_query_latency_ms": 650.0,
        "cache_hit_rate": 0.3,
    }


class TestDeploymentClassifier:
    def test_predict_proba_shape(self):
        clf = DeploymentClassifier()
        dummy_X = np.random.rand(50, 8).astype(np.float32)
        dummy_y = np.random.randint(0, 2, 50)
        clf.fit(dummy_X, dummy_y)
        proba = clf.predict_proba(dummy_X[0])
        assert len(proba) == 2
        assert abs(proba.sum() - 1.0) < 1e-5

    def test_build_training_dataset(self):
        records = [
            {"pre_deploy_metrics": {"error_rate": 0.1, "cpu_usage": 30.0}, "outcome": "success"},
            {"pre_deploy_metrics": {"error_rate": 5.0, "cpu_usage": 90.0}, "outcome": "failed"},
        ]
        X, y = build_training_dataset(records)
        assert X.shape == (2, 8)
        assert y.tolist() == [1, 0]


class TestRLAgent:
    def test_act_returns_valid_action(self):
        agent = RLAgent()
        state = np.array([0.1, 45.0, 180.0, 35.0, 55.0, 120.0, 12.0, 0.92], dtype=np.float32)
        action, confidence = agent.act(state)
        assert action in (0, 1, 2)
        assert 0.0 <= confidence <= 1.0

    def test_learn_updates_epsilon(self):
        agent = RLAgent({"epsilon_start": 1.0, "epsilon_decay": 0.9})
        state = np.zeros(8, dtype=np.float32)
        initial_epsilon = agent.epsilon
        agent.learn(state, ACTION_DEPLOY, 1.0, state, True)
        assert agent.epsilon < initial_epsilon

    def test_compute_reward_success(self):
        assert RLAgent.compute_reward("success", False) == 1.0
        assert RLAgent.compute_reward("failed", False) == -1.0
        assert RLAgent.compute_reward("degraded", True) == 0.5


class TestDecisionEngine:
    def _make_engine(self, clf_proba):
        classifier = MagicMock()
        classifier.predict_proba.return_value = np.array([1 - clf_proba, clf_proba])
        rl_agent = MagicMock()
        rl_agent.act.return_value = (ACTION_DEPLOY, clf_proba)
        config = {"confidence_threshold": 0.85, "rollback_threshold": 0.40}
        return DeploymentDecisionEngine(classifier, rl_agent, config)

    def test_approves_healthy_deployment(self, healthy_metrics):
        engine = self._make_engine(0.95)
        result = engine.evaluate(healthy_metrics)
        assert result.approved is True
        assert result.suggested_action == "deploy"

    def test_rejects_degraded_deployment(self, degraded_metrics):
        engine = self._make_engine(0.15)
        result = engine.evaluate(degraded_metrics)
        assert result.approved is False
        assert result.suggested_action == "rollback"

    def test_identifies_risk_factors(self, degraded_metrics):
        engine = self._make_engine(0.15)
        result = engine.evaluate(degraded_metrics)
        assert len(result.risk_factors) > 0
