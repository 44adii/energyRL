"""
Q-Learning Agent (Tabular)
===========================
Classic tabular Q-learning for the Smart Grid environment.
Uses state discretization to handle the continuous observation space.

Q-Learning update rule:
    Q(s, a) ← Q(s, a) + α * [r + γ * max_a' Q(s', a') - Q(s, a)]

This creates a lookup table mapping (discretized_state, action) → value.
Used as the baseline comparison against DQN.
"""

import numpy as np
import os
import pickle
from typing import Tuple, Optional


class QLearningAgent:
    """
    Tabular Q-Learning Agent with state discretization.

    The continuous state space is discretized into bins to form
    a finite Q-table. Epsilon-greedy exploration is used.

    Args:
        state_dim: Number of state dimensions (6)
        n_actions: Number of discrete actions (4)
        n_bins: Number of bins per state dimension for discretization
        lr: Learning rate α
        gamma: Discount factor γ
        epsilon_start: Initial exploration rate
        epsilon_end: Minimum exploration rate
        epsilon_decay: Decay multiplier per episode
    """

    def __init__(self,
                 state_dim: int = 6,
                 n_actions: int = 4,
                 n_bins: int = 10,
                 lr: float = 0.1,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.99):

        self.state_dim = state_dim
        self.n_actions = n_actions
        self.n_bins = n_bins
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Q-table: (n_bins^state_dim, n_actions)
        # We use a dictionary instead of full array to save memory
        # (sparse Q-table — only visited states are stored)
        self.q_table: dict = {}

        # Bin edges for each state dimension (all normalized to [0,1])
        self.bin_edges = np.linspace(0, 1, n_bins + 1)

        # Training stats
        self.episode_rewards: list = []
        self.losses: list = []

    def _discretize(self, state: np.ndarray) -> tuple:
        """
        Convert continuous state vector to discrete bin indices.

        Each dimension is independently binned into n_bins buckets.
        The resulting tuple is used as the Q-table key.

        Args:
            state: Continuous state vector, shape (state_dim,), all in [0,1]

        Returns:
            discrete_state: tuple of integer bin indices
        """
        return tuple(
            np.clip(np.digitize(state[i], self.bin_edges) - 1, 0, self.n_bins - 1)
            for i in range(self.state_dim)
        )

    def _get_q_values(self, discrete_state: tuple) -> np.ndarray:
        """Return Q-values for a state, initializing to zeros if unseen."""
        if discrete_state not in self.q_table:
            self.q_table[discrete_state] = np.zeros(self.n_actions, dtype=np.float32)
        return self.q_table[discrete_state]

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Epsilon-greedy action selection.

        Args:
            state: Continuous state observation
            training: If True, applies epsilon-greedy; if False, greedy only

        Returns:
            action: Integer action index
        """
        if training and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)

        discrete_state = self._discretize(state)
        q_values = self._get_q_values(discrete_state)
        return int(np.argmax(q_values))

    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool):
        """
        Apply the Q-learning update rule.

        Bellman update:
            Q(s,a) ← Q(s,a) + α * [r + γ * max_a' Q(s', a') - Q(s,a)]

        If done: next value = 0 (terminal state has no future return)
        """
        s = self._discretize(state)
        s_next = self._discretize(next_state)

        q_current = self._get_q_values(s)[action]

        if done:
            td_target = reward
        else:
            q_next_max = np.max(self._get_q_values(s_next))
            td_target = reward + self.gamma * q_next_max

        # TD error (Bellman residual)
        td_error = td_target - q_current

        # Update Q-value in place
        self.q_table[s][action] += self.lr * td_error

        self.losses.append(abs(td_error))
        return abs(td_error)

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, filepath: str):
        """Save Q-table to pickle file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({'q_table': self.q_table, 'epsilon': self.epsilon}, f)
        print(f"[QLearning] Q-table saved → {filepath}")

    def load(self, filepath: str):
        """Load Q-table from pickle file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.q_table = data['q_table']
        self.epsilon = data.get('epsilon', self.epsilon_end)
        print(f"[QLearning] Q-table loaded ← {filepath}")

    @property
    def q_table_size(self) -> int:
        """Number of visited states in Q-table."""
        return len(self.q_table)
