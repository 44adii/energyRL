"""
Metrics Tracker
================
Tracks, computes, and exports performance metrics during RL training.

Metrics tracked:
  - Per-episode total reward
  - Rolling average reward
  - Energy shortages (blackout events)
  - Energy wastage
  - Renewable energy fraction
  - Grid cost per episode
  - Battery state statistics
"""

import numpy as np
import json
import os
from typing import List, Dict, Optional
from collections import deque


class MetricsTracker:
    """
    Central metrics aggregator for Smart Grid RL training and evaluation.
    Supports running statistics, window averages, and JSON export.
    """

    def __init__(self, window_size: int = 50):
        self.window_size = window_size

        # ── Episode-level accumulators ────────────────────────────
        self.episode_rewards: List[float] = []
        self.episode_shortages: List[int] = []
        self.episode_wastes: List[int] = []
        self.episode_renewable_pct: List[float] = []
        self.episode_costs: List[float] = []
        self.episode_lengths: List[int] = []

        # ── Step-level (within current episode) ──────────────────
        self.step_rewards: List[float] = []
        self.step_demands: List[float] = []
        self.step_supplies: List[float] = []
        self.step_renewables: List[float] = []
        self.step_prices: List[float] = []
        self.step_soc: List[float] = []

        # ── Rolling window for convergence detection ──────────────
        self._reward_window = deque(maxlen=window_size)

        # ── Training metadata ─────────────────────────────────────
        self.best_reward = -np.inf
        self.best_episode = 0
        self.total_steps = 0

    def log_episode(self, episode_metrics: Dict, episode_num: int):
        """
        Log metrics from a completed episode.

        Args:
            episode_metrics: Dict from env.episode_metrics
            episode_num: Current episode number
        """
        total_reward = sum(episode_metrics.get('rewards', [0]))
        self.episode_rewards.append(total_reward)
        self._reward_window.append(total_reward)

        shortages = episode_metrics.get('shortages', 0)
        wastes = episode_metrics.get('wastes', 0)
        self.episode_shortages.append(shortages)
        self.episode_wastes.append(wastes)

        # Renewable percentage
        demands = episode_metrics.get('demands', [1])
        renewables = episode_metrics.get('renewables', [0])
        total_demand = sum(demands) if demands else 1
        total_renewable = sum(renewables) if renewables else 0
        ren_pct = (total_renewable / total_demand * 100) if total_demand > 0 else 0
        self.episode_renewable_pct.append(float(ren_pct))

        # Grid cost
        prices = episode_metrics.get('prices', [0.10])
        supplies = episode_metrics.get('supplies', [0])
        cost = sum(p * s * 0.1 for p, s in zip(prices, supplies))
        self.episode_costs.append(cost)

        # Episode length
        self.episode_lengths.append(len(episode_metrics.get('rewards', [])))
        self.total_steps += self.episode_lengths[-1]

        # Best episode tracking
        if total_reward > self.best_reward:
            self.best_reward = total_reward
            self.best_episode = episode_num

        # Step-level data (last episode)
        self.step_demands = episode_metrics.get('demands', [])
        self.step_supplies = episode_metrics.get('supplies', [])
        self.step_renewables = episode_metrics.get('renewables', [])
        self.step_prices = episode_metrics.get('prices', [])
        self.step_soc = episode_metrics.get('battery_soc', [])
        self.step_rewards = episode_metrics.get('rewards', [])

    @property
    def rolling_avg_reward(self) -> float:
        """Rolling average reward over last `window_size` episodes."""
        return float(np.mean(self._reward_window)) if self._reward_window else 0.0

    @property
    def has_converged(self) -> bool:
        """Simple convergence check: reward variance small over last window."""
        if len(self._reward_window) < self.window_size:
            return False
        std = float(np.std(self._reward_window))
        mean = abs(float(np.mean(self._reward_window)))
        return (std / max(mean, 1.0)) < 0.05  # <5% coefficient of variation

    def summary(self, last_n: int = 10) -> Dict:
        """Return summary statistics for last N episodes."""
        n = min(last_n, len(self.episode_rewards))
        if n == 0:
            return {}
        recent_rewards = self.episode_rewards[-n:]
        return {
            'total_episodes': len(self.episode_rewards),
            'total_steps': self.total_steps,
            'last_{n}_avg_reward': float(np.mean(recent_rewards)),
            'last_{n}_std_reward': float(np.std(recent_rewards)),
            'best_reward': float(self.best_reward),
            'best_episode': self.best_episode,
            'rolling_avg_reward': self.rolling_avg_reward,
            'avg_shortages': float(np.mean(self.episode_shortages[-n:])),
            'avg_wastes': float(np.mean(self.episode_wastes[-n:])),
            'avg_renewable_pct': float(np.mean(self.episode_renewable_pct[-n:])),
            'avg_cost': float(np.mean(self.episode_costs[-n:])),
        }

    def export(self, filepath: str):
        """Export all metrics to JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            'episode_rewards': self.episode_rewards,
            'episode_shortages': self.episode_shortages,
            'episode_wastes': self.episode_wastes,
            'episode_renewable_pct': self.episode_renewable_pct,
            'episode_costs': self.episode_costs,
            'summary': self.summary(),
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[MetricsTracker] Exported metrics to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'MetricsTracker':
        """Load metrics from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        tracker = cls()
        tracker.episode_rewards = data['episode_rewards']
        tracker.episode_shortages = data['episode_shortages']
        tracker.episode_wastes = data['episode_wastes']
        tracker.episode_renewable_pct = data['episode_renewable_pct']
        tracker.episode_costs = data['episode_costs']
        for r in tracker.episode_rewards:
            tracker._reward_window.append(r)
        return tracker
