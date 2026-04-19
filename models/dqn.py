"""
Deep Q-Network (DQN) Agent
============================
Full DQN implementation with:
  - Dueling network architecture (online + target)
  - Experience replay (uniform or prioritized)
  - Epsilon-greedy exploration with exponential decay
  - Soft target network updates (Polyak averaging)
  - Gradient clipping for training stability

Algorithm overview:
  1. Agent interacts with env using ε-greedy policy
  2. Transitions (s,a,r,s',done) stored in replay buffer
  3. Every N steps: sample mini-batch and update online Q-network
  4. Every M steps: soft-update target Q-network weights
  5. Decay epsilon after each episode

Reference: Mnih et al., Nature 2015 + Dueling, Double DQN improvements
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from typing import Optional, Tuple

from models.dqn_network import DQNNetwork
from models.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


class DQNAgent:
    """
    DQN Agent for the Smart Grid environment.

    Args:
        state_dim: State observation dimension (6)
        n_actions: Number of discrete actions (4)
        lr: Learning rate for Adam optimizer
        gamma: Discount factor for future rewards
        epsilon_start: Initial exploration rate
        epsilon_end: Minimum exploration rate
        epsilon_decay: Exponential decay factor per step
        tau: Soft update coefficient for target network
        batch_size: Mini-batch size for learning updates
        buffer_size: Maximum replay buffer capacity
        update_every: Steps between learning updates
        target_update_every: Steps between target network updates
        use_per: Use Prioritized Experience Replay
        hidden_dim: Hidden layer width
        device: 'cpu' or 'cuda'
    """

    def __init__(self,
                 state_dim: int = 6,
                 n_actions: int = 4,
                 lr: float = 3e-4,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.995,
                 tau: float = 0.005,
                 batch_size: int = 64,
                 buffer_size: int = 10_000,
                 update_every: int = 4,
                 target_update_every: int = 100,
                 use_per: bool = False,
                 hidden_dim: int = 128,
                 device: str = 'cpu'):

        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.tau = tau
        self.batch_size = batch_size
        self.update_every = update_every
        self.target_update_every = target_update_every
        self.use_per = use_per
        self.device = torch.device(device)

        # ── Online Q-Network (trained every step) ─────────────────
        self.online_net = DQNNetwork(state_dim, n_actions, hidden_dim).to(self.device)

        # ── Target Q-Network (slowly updated, provides stable targets) ──
        self.target_net = DQNNetwork(state_dim, n_actions, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # Target net is never in training mode

        # ── Optimizer ────────────────────────────────────────────
        # Adam with weight decay for regularization
        self.optimizer = optim.Adam(self.online_net.parameters(),
                                    lr=lr, weight_decay=1e-5)
        # LR scheduler: cosine annealing for better convergence
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=500, eta_min=1e-5
        )

        # ── Replay Buffer ─────────────────────────────────────────
        if use_per:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=buffer_size, state_dim=state_dim, device=device)
        else:
            self.replay_buffer = ReplayBuffer(
                capacity=buffer_size, state_dim=state_dim, device=device)

        # ── Training counters ─────────────────────────────────────
        self._step_count = 0
        self.losses: list = []
        self.q_values: list = []

    # ─────────────────────────────────────────────────────────────
    # ACTION SELECTION
    # ─────────────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Epsilon-greedy action selection.

        During training: random action with probability ε (exploration)
                         greedy action with probability 1-ε (exploitation)
        During evaluation: always greedy.

        Args:
            state: Current observation vector (shape: state_dim)
            training: Whether in training mode

        Returns:
            action: Integer action index
        """
        if training and np.random.rand() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.n_actions)

        # Exploit: greedy action from online Q-network
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.online_net.eval()
        with torch.no_grad():
            q_vals = self.online_net(state_tensor)
        self.online_net.train()

        # Log Q-value statistics for monitoring
        self.q_values.append(q_vals.max().item())

        return q_vals.argmax(dim=-1).item()

    # ─────────────────────────────────────────────────────────────
    # EXPERIENCE STORAGE
    # ─────────────────────────────────────────────────────────────

    def store_transition(self, state, action, reward, next_state, done):
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self._step_count += 1

    # ─────────────────────────────────────────────────────────────
    # LEARNING
    # ─────────────────────────────────────────────────────────────

    def learn(self) -> Optional[float]:
        """
        Perform one gradient update step on the online Q-network.

        Uses Double DQN to reduce overestimation bias:
          - Online net selects best next action: a* = argmax_a Q_online(s', a)
          - Target net evaluates that action: Q_target(s', a*)
          - TD target: r + γ * Q_target(s', a*) (if not done)

        Returns:
            loss: Training loss value (or None if buffer not ready)
        """
        if not self.replay_buffer.is_ready:
            return None
        if self._step_count % self.update_every != 0:
            return None

        # ── Sample mini-batch ─────────────────────────────────────
        if self.use_per:
            states, actions, rewards, next_states, dones, weights, indices = \
                self.replay_buffer.sample(self.batch_size)
        else:
            states, actions, rewards, next_states, dones = \
                self.replay_buffer.sample(self.batch_size)
            weights = torch.ones(self.batch_size).to(self.device)

        # ── Double DQN TD Target ──────────────────────────────────
        with torch.no_grad():
            # Step 1: Online net selects best action for next states
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            # Step 2: Target net evaluates those actions
            next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            # TD target: r + γ * Q_target(s', a*) * (1 - done)
            td_targets = rewards + self.gamma * next_q_values * (1 - dones)

        # ── Current Q-values ──────────────────────────────────────
        # Q(s, a) for the actions that were actually taken
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ── Compute Loss ──────────────────────────────────────────
        td_errors = td_targets - current_q
        # Huber loss (smooth L1): more robust than MSE to outliers
        loss = (weights * F.huber_loss(current_q, td_targets, reduction='none')).mean()

        # ── Backpropagation ───────────────────────────────────────
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping prevents exploding gradients
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ── Update PER priorities ─────────────────────────────────
        if self.use_per:
            self.replay_buffer.update_priorities(
                indices, td_errors.detach().cpu().numpy()
            )

        # ── Soft Target Network Update ────────────────────────────
        if self._step_count % self.target_update_every == 0:
            self._soft_update_target()

        loss_val = loss.item()
        self.losses.append(loss_val)
        return loss_val

    def _soft_update_target(self):
        """
        Polyak averaging target network update:
            θ_target = τ * θ_online + (1-τ) * θ_target

        Gradual update preserves stability (vs sudden hard copy).
        """
        for target_param, online_param in zip(
                self.target_net.parameters(), self.online_net.parameters()):
            target_param.data.copy_(
                self.tau * online_param.data + (1 - self.tau) * target_param.data
            )

    # ─────────────────────────────────────────────────────────────
    # EPSILON MANAGEMENT
    # ─────────────────────────────────────────────────────────────

    def decay_epsilon(self):
        """Exponential epsilon decay after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ─────────────────────────────────────────────────────────────
    # MODEL PERSISTENCE
    # ─────────────────────────────────────────────────────────────

    def save(self, filepath: str):
        """Export trained model to .pth file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'online_net_state': self.online_net.state_dict(),
            'target_net_state': self.target_net.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self._step_count,
        }, filepath)
        print(f"[DQNAgent] Model saved → {filepath}")

    def load(self, filepath: str):
        """Load trained model from .pth file."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.online_net.load_state_dict(checkpoint['online_net_state'])
        self.target_net.load_state_dict(checkpoint['target_net_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
        self._step_count = checkpoint.get('step_count', 0)
        print(f"[DQNAgent] Model loaded ← {filepath}")

    def eval_mode(self):
        """Switch to evaluation mode (greedy, no epsilon)."""
        self.epsilon = 0.0
        self.online_net.eval()


# Avoid circular import
import torch.nn.functional as F
