"""
DQN Training Script
=====================
Main training loop for the Deep Q-Network agent on the Smart Grid environment.

Usage:
    python training/train_dqn.py                    # Full training (500 episodes)
    python training/train_dqn.py --fast             # Fast mode (50 episodes)
    python training/train_dqn.py --episodes 200     # Custom episode count
    python training/train_dqn.py --per              # Use Prioritized Experience Replay

Outputs:
    saved_models/dqn_smartgrid.pth    - Trained model weights
    outputs/training_dashboard.png    - Training visualization
    outputs/reward_curve.png          - Reward progression
    outputs/metrics_dqn.json          - Exported metrics
"""

import sys
import os
import argparse
import time
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.smart_grid_env import SmartGridEnv
from models.dqn import DQNAgent
from utils.metrics import MetricsTracker
from utils.visualizer import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(description='Train DQN on Smart Grid Environment')
    parser.add_argument('--episodes', type=int, default=500,
                        help='Number of training episodes (default: 500)')
    parser.add_argument('--fast', action='store_true',
                        help='Fast mode: 50 episodes with smaller network')
    parser.add_argument('--per', action='store_true',
                        help='Use Prioritized Experience Replay')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden-dim', type=int, default=128,
                        help='Hidden layer size (use 64 for fast mode)')
    parser.add_argument('--save-every', type=int, default=100,
                        help='Save checkpoint every N episodes')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-visualize', action='store_true',
                        help='Skip plot generation')
    return parser.parse_args()


def train(args):
    print("=" * 60)
    print("  🔋 Smart Grid Energy Management — DQN Training")
    print("=" * 60)

    # Apply fast mode overrides
    if args.fast:
        args.episodes = 50
        args.hidden_dim = 64
        args.batch_size = 32
        print("⚡ Fast mode: 50 episodes, reduced network size")

    print(f"  Episodes:    {args.episodes}")
    print(f"  LR:          {args.lr}")
    print(f"  Gamma:       {args.gamma}")
    print(f"  PER:         {args.per}")
    print(f"  Hidden dim:  {args.hidden_dim}")
    print("=" * 60)

    # ── Setup ─────────────────────────────────────────────────────
    np.random.seed(args.seed)
    env = SmartGridEnv(seed=args.seed)
    agent = DQNAgent(
        state_dim=6,
        n_actions=4,
        lr=args.lr,
        gamma=args.gamma,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        tau=0.005,
        batch_size=args.batch_size,
        buffer_size=10_000,
        update_every=4,
        target_update_every=100,
        use_per=args.per,
        hidden_dim=args.hidden_dim,
    )
    tracker = MetricsTracker(window_size=min(50, args.episodes))
    visualizer = Visualizer(output_dir='outputs')

    os.makedirs('saved_models', exist_ok=True)
    best_reward = -np.inf
    start_time = time.time()

    # ── Training Loop ─────────────────────────────────────────────
    for episode in range(args.episodes):
        state, _ = env.reset(seed=args.seed + episode)
        total_reward = 0.0
        step = 0

        while True:
            # 1. Select action (ε-greedy)
            action = agent.select_action(state, training=True)

            # 2. Execute action in environment
            next_state, reward, terminated, truncated, info = env.step(action)

            # 3. Store transition in replay buffer
            done = terminated or truncated
            agent.store_transition(state, action, reward, next_state, done)

            # 4. Learn from replay buffer
            agent.learn()

            state = next_state
            total_reward += reward
            step += 1

            if done:
                break

        # ── Post-episode updates ───────────────────────────────────
        agent.decay_epsilon()
        tracker.log_episode(env.episode_metrics, episode)

        # ── Logging ───────────────────────────────────────────────
        if (episode + 1) % 10 == 0:
            elapsed = time.time() - start_time
            eps_per_sec = (episode + 1) / elapsed
            eta = (args.episodes - episode - 1) / max(eps_per_sec, 0.01)
            print(f"  Ep {episode+1:4d}/{args.episodes} | "
                  f"Reward: {total_reward:8.2f} | "
                  f"Avg: {tracker.rolling_avg_reward:7.2f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Shortages: {env.episode_metrics['shortages']:2d} | "
                  f"ETA: {eta:.0f}s")

        # ── Best model checkpoint ──────────────────────────────────
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save('saved_models/dqn_best.pth')

        # ── Periodic checkpoint ───────────────────────────────────
        if (episode + 1) % args.save_every == 0:
            agent.save(f'saved_models/dqn_ep{episode+1}.pth')

    # ── Final save ────────────────────────────────────────────────
    agent.save('saved_models/dqn_smartgrid.pth')
    tracker.export('outputs/metrics_dqn.json')

    # ── Results summary ───────────────────────────────────────────
    summary = tracker.summary(last_n=min(20, args.episodes))
    print("\n" + "=" * 60)
    print("  ✅ Training Complete!")
    print(f"  Best reward:       {best_reward:.2f}")
    print(f"  Final avg reward:  {tracker.rolling_avg_reward:.2f}")
    print(f"  Avg shortages:     {summary.get('avg_shortages', 0):.2f}")
    print(f"  Renewable usage:   {summary.get('avg_renewable_pct', 0):.1f}%")
    print(f"  Total time:        {time.time() - start_time:.1f}s")
    print("=" * 60)

    # ── Visualization ─────────────────────────────────────────────
    if not args.no_visualize:
        print("\n📊 Generating plots...")
        visualizer.plot_reward_curve(tracker.episode_rewards, save=True)
        visualizer.plot_demand_supply(
            list(range(24)),
            tracker.step_demands,
            tracker.step_supplies,
            tracker.step_renewables,
            save=True
        )
        visualizer.plot_battery(tracker.step_soc, env.battery.SoH, save=True)
        visualizer.plot_training_dashboard(tracker, env.episode_metrics, save=True)
        print("  Plots saved to outputs/")

    return agent, tracker


if __name__ == '__main__':
    args = parse_args()
    train(args)
