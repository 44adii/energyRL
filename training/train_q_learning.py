"""
Q-Learning Training Script
============================
Training loop for the tabular Q-Learning agent.

Usage:
    python training/train_q_learning.py
    python training/train_q_learning.py --episodes 300 --bins 15
    python training/train_q_learning.py --fast
"""

import sys
import os
import argparse
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.smart_grid_env import SmartGridEnv
from models.q_learning import QLearningAgent
from utils.metrics import MetricsTracker
from utils.visualizer import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(description='Train Q-Learning on Smart Grid')
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--bins', type=int, default=10,
                        help='Discretization bins per state dimension')
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def train(args):
    print("=" * 55)
    print("  📊 Smart Grid — Q-Learning Training")
    print("=" * 55)
    if args.fast:
        args.episodes = 50
    print(f"  Episodes: {args.episodes} | Bins: {args.bins}")
    print(f"  LR: {args.lr} | Gamma: {args.gamma}")
    print("=" * 55)

    np.random.seed(args.seed)
    env = SmartGridEnv(seed=args.seed)
    agent = QLearningAgent(
        state_dim=6,
        n_actions=4,
        n_bins=args.bins,
        lr=args.lr,
        gamma=args.gamma,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99,
    )
    tracker = MetricsTracker(window_size=min(50, args.episodes))
    os.makedirs('saved_models', exist_ok=True)

    best_reward = -np.inf
    start_time = time.time()

    for episode in range(args.episodes):
        state, _ = env.reset(seed=args.seed + episode)
        total_reward = 0.0

        while True:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Q-Learning update (immediate, no buffer needed)
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        tracker.log_episode(env.episode_metrics, episode)

        if total_reward > best_reward:
            best_reward = total_reward

        if (episode + 1) % 10 == 0:
            print(f"  Ep {episode+1:4d}/{args.episodes} | "
                  f"Reward: {total_reward:7.2f} | "
                  f"Avg: {tracker.rolling_avg_reward:6.2f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Q-table size: {agent.q_table_size:5d}")

    agent.save('saved_models/q_learning.pkl')
    tracker.export('outputs/metrics_q_learning.json')

    print("\n" + "=" * 55)
    print("  ✅ Q-Learning Training Complete!")
    print(f"  Best reward:    {best_reward:.2f}")
    print(f"  Final avg:      {tracker.rolling_avg_reward:.2f}")
    print(f"  Q-table states: {agent.q_table_size}")
    print(f"  Time:           {time.time()-start_time:.1f}s")
    print("=" * 55)

    # Plot reward curve
    viz = Visualizer()
    viz.plot_reward_curve(
        tracker.episode_rewards,
        title='Q-Learning Reward Curve',
        save=True
    )
    return agent, tracker


if __name__ == '__main__':
    args = parse_args()
    train(args)
