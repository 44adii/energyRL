"""
DQN Neural Network Architecture
================================
Deep Q-Network for discrete action selection in the Smart Grid environment.

Architecture: Dueling DQN with separate Advantage and Value streams.
This improves learning stability over standard DQN by decomposing Q-values:
    Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))

References:
  - Mnih et al. "Human-level control through deep reinforcement learning" (Nature 2015)
  - Wang et al. "Dueling Network Architectures for Deep RL" (ICML 2016)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DQNNetwork(nn.Module):
    """
    Dueling Deep Q-Network.

    Shared feature extraction → separate Value and Advantage streams.
    Uses layer normalization instead of batch normalization for better
    stability with small batch sizes typical in RL.

    Args:
        state_dim: Dimension of state observation (6 for smart grid)
        n_actions: Number of discrete actions (4 for smart grid)
        hidden_dim: Width of hidden layers (default 128)
    """

    def __init__(self, state_dim: int = 6, n_actions: int = 4, hidden_dim: int = 128):
        super().__init__()

        # ── Shared Feature Extractor ──────────────────────────────
        # Processes raw state into rich feature representation
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # ── Value Stream V(s) ─────────────────────────────────────
        # Estimates the value of being in state s (action-independent)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # ── Advantage Stream A(s,a) ───────────────────────────────
        # Estimates advantage of each action relative to average
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_actions),
        )

        # Initialize weights for stable training
        self._initialize_weights()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: state → Q-values for all actions.

        Dueling combination:
            Q(s,a) = V(s) + [A(s,a) - mean_a'(A(s,a'))]
        Subtracting mean advantage makes Q unique (identifiability fix).
        """
        features = self.feature_net(state)

        value     = self.value_stream(features)        # Shape: (batch, 1)
        advantage = self.advantage_stream(features)    # Shape: (batch, n_actions)

        # Combine: mean-centered advantages + value
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values

    def _initialize_weights(self):
        """Xavier/Kaiming initialization for stable gradient flow."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def get_action(self, state: torch.Tensor) -> int:
        """Greedy action selection (no gradient computation)."""
        with torch.no_grad():
            q_values = self.forward(state)
            return q_values.argmax(dim=-1).item()
