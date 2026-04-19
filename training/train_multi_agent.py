"""
Multi-Agent RL Training
========================
Trains multiple DQN agents simultaneously across 3 grid regions.

In this setup:
  - Each region (North, South, West) is an independent grid with its own:
    - Demand pattern (city vs industrial vs mixed)
    - Renewable resources (different solar/wind profiles)
    - Battery storage
  - Agents can share renewable surplus with neighbors (cooperative grid)
  - Inter-regional energy transfer modeled as a bonus reward

This demonstrates scalable RL for distributed grid management.

Usage:
    python training/train_multi_agent.py
    python training/train_multi_agent.py --fast
"""

import sys
import os
import argparse
import numpy as np
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.smart_grid_env import SmartGridEnv
from env.data_generator import DataGenerator
from models.dqn import DQNAgent
from utils.metrics import MetricsTracker
from utils.visualizer import Visualizer


# ── Regional configuration ─────────────────────────────────────────
REGION_CONFIGS = {
    'North': {
        'description': 'Residential city — high evening peak',
        'demand_scale': 1.2,   # 20% higher demand
        'solar_scale': 0.8,    # Less solar (more clouds)
        'wind_scale': 1.3,     # More wind (coastal)
        'battery_cap': 250.0,
        'seed': 42,
    },
    'South': {
        'description': 'Industrial zone — flat demand, high solar',
        'demand_scale': 0.9,
        'solar_scale': 1.4,    # Desert region, high solar
        'wind_scale': 0.6,
        'battery_cap': 180.0,
        'seed': 100,
    },
    'West': {
        'description': 'Mixed — balanced demand, wind-heavy',
        'demand_scale': 1.0,
        'solar_scale': 1.0,
        'wind_scale': 1.2,
        'battery_cap': 200.0,
        'seed': 200,
    },
}

TRANSFER_CAPACITY = 100.0   # Max kWh transferable between regions per step
TRANSFER_EFFICIENCY = 0.95  # Transmission line loss


class MultiRegionGrid:
    """
    Wrapper managing multiple grid environments simultaneously.
    Handles inter-regional energy trading.
    """

    def __init__(self, configs: dict = REGION_CONFIGS):
        self.region_names = list(configs.keys())
        self.envs = {}
        self.configs = configs

        for name, cfg in configs.items():
            env = SmartGridEnv(
                battery_capacity=cfg['battery_cap'],
                seed=cfg['seed']
            )
            self.envs[name] = env

    def reset_all(self) -> dict:
        """Reset all regions and return initial observations."""
        return {name: env.reset()[0] for name, env in self.envs.items()}

    def step_all(self, actions: dict) -> tuple:
        """
        Step all environments with their respective actions.
        Then handle inter-regional surplus sharing.

        Returns:
            next_states, rewards, dones, infos (all dicts keyed by region)
        """
        next_states, rewards, dones, infos = {}, {}, {}, {}

        for name in self.region_names:
            env = self.envs[name]
            cfg = self.configs[name]
            action = actions[name]

            obs, reward, terminated, truncated, info = env.step(action)
            next_states[name] = obs
            rewards[name] = reward
            dones[name] = terminated or truncated
            infos[name] = info

        # ── Inter-regional energy sharing ─────────────────────────
        # Surplus regions can donate to deficit regions
        surpluses = {}
        deficits = {}
        for name, info in infos.items():
            balance = info['supply'] - info['demand']
            if balance > 50:   # Has surplus
                surpluses[name] = balance
            elif balance < -50:  # Has deficit
                deficits[name] = abs(balance)

        # Match surplus → deficit (simple greedy matching)
        for surplus_region, surplus_kwh in surpluses.items():
            for deficit_region, deficit_kwh in deficits.items():
                transfer = min(surplus_kwh, deficit_kwh, TRANSFER_CAPACITY)
                if transfer > 10:
                    # Cooperative reward: share the savings
                    received = transfer * TRANSFER_EFFICIENCY
                    rewards[surplus_region] += 1.5   # Incentive for sharing
                    rewards[deficit_region] += 2.0 * (received / max(deficit_kwh, 1))

        return next_states, rewards, dones, infos


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def train(args):
    print("=" * 60)
    print("  🌐 Multi-Agent Smart Grid — 3-Region Training")
    print("=" * 60)

    if args.fast:
        args.episodes = 30
        print("⚡ Fast mode: 30 episodes")

    np.random.seed(args.seed)
    grid = MultiRegionGrid()

    # Create one DQN agent per region
    agents = {
        name: DQNAgent(
            state_dim=6, n_actions=4,
            lr=3e-4, gamma=0.99,
            epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.994,
            batch_size=32, buffer_size=5000,
            hidden_dim=64,
        )
        for name in REGION_CONFIGS
    }

    trackers = {name: MetricsTracker() for name in REGION_CONFIGS}
    os.makedirs('saved_models', exist_ok=True)
    start_time = time.time()

    for episode in range(args.episodes):
        states = grid.reset_all()
        total_rewards = {name: 0.0 for name in REGION_CONFIGS}

        while True:
            # Each region selects its action independently
            actions = {
                name: agents[name].select_action(states[name], training=True)
                for name in REGION_CONFIGS
            }

            next_states, rewards, dones, infos = grid.step_all(actions)

            # Each agent stores and learns from its own transitions
            all_done = True
            for name in REGION_CONFIGS:
                agents[name].store_transition(
                    states[name], actions[name], rewards[name],
                    next_states[name], dones[name]
                )
                agents[name].learn()
                total_rewards[name] += rewards[name]
                if not dones[name]:
                    all_done = False

            states = next_states
            if all_done:
                break

        # Post-episode
        for name in REGION_CONFIGS:
            agents[name].decay_epsilon()
            trackers[name].log_episode(grid.envs[name].episode_metrics, episode)

        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(list(total_rewards.values()))
            print(f"  Ep {episode+1:3d}/{args.episodes} | "
                  f"Avg Total: {avg_reward:7.2f} | "
                  + " | ".join(f"{n[:1]}: {r:.0f}" for n, r in total_rewards.items()))

    # Save all agents
    for name, agent in agents.items():
        agent.save(f'saved_models/dqn_multiagent_{name.lower()}.pth')

    print("\n" + "=" * 60)
    print("  ✅ Multi-Agent Training Complete!")
    for name, tracker in trackers.items():
        print(f"  Region {name}: Avg Reward = {tracker.rolling_avg_reward:.2f}")
    print(f"  Time: {time.time() - start_time:.1f}s")
    print("=" * 60)

    # Plot comparison across regions
    viz = Visualizer()
    results = {
        name: {
            'avg_reward': tracker.rolling_avg_reward,
            'shortages': np.mean(tracker.episode_shortages),
            'renewable_pct': np.mean(tracker.episode_renewable_pct),
        }
        for name, tracker in trackers.items()
    }
    viz.plot_comparison(results, save=True)

    return agents, trackers


if __name__ == '__main__':
    args = parse_args()
    train(args)
