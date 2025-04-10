"""Reinforcement Learning agent for continuous deployment strategy improvement."""
from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Action indices
ACTION_DEPLOY = 0
ACTION_HOLD = 1
ACTION_ROLLBACK = 2
ACTION_NAMES = {ACTION_DEPLOY: "deploy", ACTION_HOLD: "hold", ACTION_ROLLBACK: "rollback"}


class ReplayBuffer:
    def __init__(self, capacity: int = 10_000) -> None:
        self._buf: deque[tuple] = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self._buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> list[tuple]:
        indices = np.random.choice(len(self._buf), size=batch_size, replace=False)
        return [self._buf[i] for i in indices]

    def __len__(self) -> int:
        return len(self._buf)


class QTable:
    """Tabular Q-learning — used for offline/low-data scenarios."""

    def __init__(self, n_bins: int = 5, n_actions: int = 3) -> None:
        self.n_bins = n_bins
        self.n_actions = n_actions
        self._bins = np.linspace(0, 1, n_bins + 1)[1:-1]
        self._q: dict[tuple, np.ndarray] = {}

    def _discretize(self, state: np.ndarray) -> tuple:
        return tuple(int(np.digitize(v, self._bins)) for v in np.clip(state, 0, 1))

    def get_q(self, state: np.ndarray) -> np.ndarray:
        key = self._discretize(state)
        if key not in self._q:
            self._q[key] = np.zeros(self.n_actions)
        return self._q[key]

    def update(self, state, action, target) -> None:
        key = self._discretize(state)
        if key not in self._q:
            self._q[key] = np.zeros(self.n_actions)
        self._q[key][action] = target


class RLAgent:
    """
    Epsilon-greedy Q-learning agent that maps deployment metrics → action.
    Trains incrementally as deployment outcomes arrive.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.gamma: float = cfg.get("gamma", 0.95)
        self.alpha: float = cfg.get("alpha", 0.1)
        self.epsilon: float = cfg.get("epsilon_start", 1.0)
        self.epsilon_min: float = cfg.get("epsilon_min", 0.05)
        self.epsilon_decay: float = cfg.get("epsilon_decay", 0.995)
        self._qtable = QTable()
        self._replay = ReplayBuffer()
        self._step = 0

    def act(self, state: np.ndarray) -> tuple[int, float]:
        """Return (action, confidence).  Confidence = max Q-value normalised to [0,1]."""
        q_values = self._qtable.get_q(state)
        if np.random.random() < self.epsilon:
            action = np.random.randint(0, 3)
            confidence = 0.33
        else:
            action = int(np.argmax(q_values))
            q_range = q_values.max() - q_values.min()
            confidence = float(np.clip(q_range / (q_range + 1e-6), 0.0, 1.0))
        return action, confidence

    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float:
        self._replay.push(state, action, reward, next_state, done)
        self._step += 1

        q_current = self._qtable.get_q(state)[action]
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * self._qtable.get_q(next_state).max()

        td_error = td_target - q_current
        self._qtable.update(state, action, q_current + self.alpha * td_error)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return float(td_error)

    @staticmethod
    def compute_reward(outcome: str, rollback_triggered: bool) -> float:
        """Map deployment outcome to scalar reward signal."""
        if outcome == "success" and not rollback_triggered:
            return 1.0
        elif outcome == "degraded" and not rollback_triggered:
            return -0.5
        elif rollback_triggered and outcome == "success":
            return 0.2  # unnecessary rollback — small positive (system still stable)
        elif rollback_triggered and outcome == "degraded":
            return 0.5  # correct rollback
        else:
            return -1.0  # deployment failure, no rollback

    def save(self, path: str) -> None:
        import pickle
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"qtable": self._qtable, "epsilon": self.epsilon, "step": self._step}, f)

    def load(self, path: str) -> None:
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._qtable = data["qtable"]
        self.epsilon = data["epsilon"]
        self._step = data["step"]
