"""
Experience Replay Buffer
=========================
Implements a prioritized experience replay memory for DQN training.

Standard replay buffer stores (s, a, r, s', done) tuples and samples
random mini-batches to break temporal correlations between training samples.

Two variants:
  - ReplayBuffer: Uniform random sampling (standard DQN)
  - PrioritizedReplayBuffer: Prioritized experience replay (PER)
    Samples transitions proportional to their TD error magnitude,
    focusing learning on the most informative experiences.
"""

import numpy as np
import torch
from collections import deque, namedtuple
from typing import Tuple, Optional


# Named tuple for clean experience storage
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Uniform Random Experience Replay Buffer.

    Stores a fixed-size circular buffer of transitions.
    Mini-batches are sampled uniformly at random.

    Args:
        capacity: Maximum transitions to store
        state_dim: Dimension of state vector
        device: PyTorch device (cpu/cuda)
    """

    def __init__(self, capacity: int = 10_000,
                 state_dim: int = 6,
                 device: str = 'cpu'):
        self.capacity = capacity
        self.state_dim = state_dim
        self.device = torch.device(device)

        # Pre-allocate numpy arrays for efficiency
        self.states      = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions     = np.zeros((capacity,), dtype=np.int64)
        self.rewards     = np.zeros((capacity,), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones       = np.zeros((capacity,), dtype=np.float32)

        self._ptr = 0       # Write pointer
        self._size = 0      # Current number of stored experiences

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        """Store a single transition in the buffer."""
        self.states[self._ptr]      = state
        self.actions[self._ptr]     = action
        self.rewards[self._ptr]     = reward
        self.next_states[self._ptr] = next_state
        self.dones[self._ptr]       = float(done)

        # Circular buffer: overwrite oldest entry
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a random mini-batch of transitions.

        Returns:
            Tuple of tensors: (states, actions, rewards, next_states, dones)
        """
        indices = np.random.randint(0, self._size, size=batch_size)

        return (
            torch.FloatTensor(self.states[indices]).to(self.device),
            torch.LongTensor(self.actions[indices]).to(self.device),
            torch.FloatTensor(self.rewards[indices]).to(self.device),
            torch.FloatTensor(self.next_states[indices]).to(self.device),
            torch.FloatTensor(self.dones[indices]).to(self.device),
        )

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        """True when buffer has enough samples to start training."""
        return self._size >= 512


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER) Buffer.

    Samples experiences with probability proportional to their
    TD-error priority: P(i) ∝ |δ_i + ε|^α

    Importance sampling weights correct for the non-uniform sampling bias:
        w_i = (N * P(i))^(-β) / max_j w_j

    Paper: Schaul et al., "Prioritized Experience Replay" (ICLR 2016)
    """

    def __init__(self, capacity: int = 10_000,
                 state_dim: int = 6,
                 alpha: float = 0.6,      # Priority exponent (0=uniform, 1=full)
                 beta: float = 0.4,       # IS correction exponent (annealed to 1)
                 beta_increment: float = 1e-4,
                 epsilon: float = 1e-6,   # Min priority to avoid zero
                 device: str = 'cpu'):
        self.capacity = capacity
        self.state_dim = state_dim
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        self.device = torch.device(device)

        self._ptr = 0
        self._size = 0

        # Storage arrays
        self.states      = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions     = np.zeros((capacity,), dtype=np.int64)
        self.rewards     = np.zeros((capacity,), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones       = np.zeros((capacity,), dtype=np.float32)

        # Priority storage (using sum-tree would be O(log N), this is O(N) simple version)
        self.priorities  = np.zeros((capacity,), dtype=np.float32)
        self._max_priority = 1.0

    def push(self, state, action, reward, next_state, done):
        """Store transition with maximum current priority (optimistic initialization)."""
        self.states[self._ptr]      = state
        self.actions[self._ptr]     = action
        self.rewards[self._ptr]     = reward
        self.next_states[self._ptr] = next_state
        self.dones[self._ptr]       = float(done)
        # New transitions get max priority to ensure they are sampled at least once
        self.priorities[self._ptr]  = self._max_priority

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a prioritized mini-batch with IS weights.

        Returns:
            (states, actions, rewards, next_states, dones, weights, indices)
        """
        priorities = self.priorities[:self._size] ** self.alpha
        probs = priorities / priorities.sum()

        indices = np.random.choice(self._size, batch_size, p=probs, replace=False)

        # Importance sampling weights
        N = self._size
        weights = (N * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize

        # Anneal beta toward 1.0 (reduces IS bias correction over training)
        self.beta = min(1.0, self.beta + self.beta_increment)

        return (
            torch.FloatTensor(self.states[indices]).to(self.device),
            torch.LongTensor(self.actions[indices]).to(self.device),
            torch.FloatTensor(self.rewards[indices]).to(self.device),
            torch.FloatTensor(self.next_states[indices]).to(self.device),
            torch.FloatTensor(self.dones[indices]).to(self.device),
            torch.FloatTensor(weights).to(self.device),
            indices,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Update priorities based on new TD errors after learning."""
        new_priorities = (np.abs(td_errors) + self.epsilon)
        self.priorities[indices] = new_priorities
        self._max_priority = max(self._max_priority, new_priorities.max())

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        return self._size >= 512
