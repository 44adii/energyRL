"""
Evaluation & Comparison Script
================================
Compares three strategies on the Smart Grid environment:
  1. DQN Agent (trained)
  2. Q-Learning Agent (trained)
  3. Rule-Based Heuristic (hand-crafted policy)

Runs each agent for 50 evaluation episodes and reports:
  - Average reward
  - Blackout events
  - Energy wastage
  - Renewable usage %
  - Grid cost
  - Battery efficiency

Usage:
    python training/evaluate.py
    python training/evaluate.py --episodes 20 --fast
"""

import sys
import os
import argparse
import numpy as np
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.smart_grid_env import SmartGridEnv, ACTION_INCREASE_SUPPLY, ACTION_DECREASE_SUPPLY
from env.smart_grid_env import ACTION_STORE_BATTERY, ACTION_USE_BATTERY
from models.dqn import DQNAgent
from models.q_learning import QLearningAgent
from utils.metrics import MetricsTracker
from utils.visualizer import Visualizer


# ── Rule-Based Heuristic Agent ─────────────────────────────────────
class RuleBasedAgent:
    """
    Hand-crafted rule-based policy for the Smart Grid.

    Rules (in priority order):
      1. If battery low (<20%) and demand high → use battery
      2. If renewable energy is high (>demand) → store excess
      3. If demand > supply → increase supply
      4. If supply >> demand → decrease supply (avoid waste)
      5. Default: maintain current supply level (increase slightly)
    """

    def select_action(self, state: np.ndarray) -> int:
        demand_norm, hour_norm, solar_norm, wind_norm, battery_soc, price_norm = state

        demand = demand_norm * 1200
        renewable = (solar_norm + wind_norm) * 400
        hour = hour_norm * 23
        price = price_norm * 0.40

        # Rule 1: Battery nearly empty AND it's peak hours → use battery if possible
        if battery_soc < 0.15 and demand > 700:
            return ACTION_USE_BATTERY

        # Rule 2: Renewable energy greatly exceeds demand → store in battery
        if renewable > demand * 1.3 and battery_soc < 0.85:
            return ACTION_STORE_BATTERY

        # Rule 3: Use battery during expensive peak hours if charged
        if price > 0.22 and battery_soc > 0.4 and 17 <= hour <= 21:
            return ACTION_USE_BATTERY

        # Rule 4: Demand is very high → increase supply
        if demand > 850:
            return ACTION_INCREASE_SUPPLY

        # Rule 5: Supply clearly exceeds demand → decrease to save cost
        if renewable > demand * 1.5:
            return ACTION_DECREASE_SUPPLY

        # Rule 6: Nighttime low demand → decrease
        if hour < 6 or hour > 22:
            return ACTION_DECREASE_SUPPLY

        # Default: slight increase to ensure coverage
        return ACTION_INCREASE_SUPPLY


def evaluate_agent(agent, env: SmartGridEnv, n_episodes: int,
                   is_rule_based: bool = False) -> dict:
    """Run evaluation episodes and collect metrics."""
    tracker = MetricsTracker()
    all_rewards = []
    all_shortages = []
    all_renewable_pct = []
    all_costs = []
    all_wastes = []

    for ep in range(n_episodes):
        state, _ = env.reset(seed=1000 + ep)
        total_reward = 0.0

        while True:
            if is_rule_based:
                action = agent.select_action(state)
            else:
                action = agent.select_action(state, training=False)

            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        tracker.log_episode(env.episode_metrics, ep)
        all_rewards.append(total_reward)

        m = env.episode_metrics
        all_shortages.append(m['shortages'])
        all_wastes.append(m['wastes'])

        demands = m['demands']
        renewables = m['renewables']
        total_d = sum(demands) if demands else 1
        total_r = sum(renewables) if renewables else 0
        all_renewable_pct.append((total_r / total_d * 100) if total_d > 0 else 0)

        prices = m['prices']
        supplies = m['supplies']
        cost = sum(p * s * 0.1 for p, s in zip(prices, supplies))
        all_costs.append(cost)

    results = {
        'avg_reward':        float(np.mean(all_rewards)),
        'std_reward':        float(np.std(all_rewards)),
        'best_reward':       float(np.max(all_rewards)),
        'shortages':         float(np.mean(all_shortages)),
        'wastes':            float(np.mean(all_wastes)),
        'renewable_pct':     float(np.mean(all_renewable_pct)),
        'avg_cost':          float(np.mean(all_costs)),
        'all_rewards':       all_rewards,
    }
    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate and compare agents')
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--skip-dqn', action='store_true',
                        help='Skip DQN if no saved model available')
    parser.add_argument('--skip-ql', action='store_true')
    return parser.parse_args()


def compare(args):
    print("=" * 65)
    print("  🏆 Smart Grid Agent Comparison: DQN vs Q-Learning vs Rule-Based")
    print("=" * 65)

    if args.fast:
        args.episodes = 10

    env = SmartGridEnv(seed=999)
    results = {}

    # ── 1. DQN Agent ──────────────────────────────────────────────
    if not args.skip_dqn and os.path.exists('saved_models/dqn_best.pth'):
        print("\n[1/3] Evaluating DQN Agent...")
        # Try multiple hidden dimensions to handle fast vs full training modes
        dqn_agent = None
        for hdim in [64, 128, 256]:
            try:
                candidate = DQNAgent(state_dim=6, n_actions=4, hidden_dim=hdim)
                candidate.load('saved_models/dqn_best.pth')
                dqn_agent = candidate
                break
            except Exception:
                continue
        if dqn_agent is None:
            print("  ⚠ Could not load DQN model — skipping")
            results['DQN'] = {'avg_reward': 0, 'shortages': 0,
                              'renewable_pct': 0, 'wastes': 0, 'avg_cost': 0}
        else:
            dqn_agent.eval_mode()
            results['DQN'] = evaluate_agent(dqn_agent, env, args.episodes)
        print(f"  ✓ Avg Reward: {results['DQN']['avg_reward']:.2f} | "
              f"Shortages: {results['DQN']['shortages']:.1f} | "
              f"Renewable: {results['DQN']['renewable_pct']:.1f}%")
    else:
        print("[1/3] DQN model not found — skipping (run train_dqn.py first)")
        results['DQN'] = {'avg_reward': 0, 'shortages': 0,
                          'renewable_pct': 0, 'wastes': 0, 'avg_cost': 0}

    # ── 2. Q-Learning Agent ───────────────────────────────────────
    if not args.skip_ql and os.path.exists('saved_models/q_learning.pkl'):
        print("\n[2/3] Evaluating Q-Learning Agent...")
        ql_agent = QLearningAgent(state_dim=6, n_actions=4, n_bins=10)
        ql_agent.load('saved_models/q_learning.pkl')
        ql_agent.epsilon = 0.0   # Pure greedy
        results['Q-Learning'] = evaluate_agent(ql_agent, env, args.episodes)
        print(f"  ✓ Avg Reward: {results['Q-Learning']['avg_reward']:.2f} | "
              f"Shortages: {results['Q-Learning']['shortages']:.1f} | "
              f"Renewable: {results['Q-Learning']['renewable_pct']:.1f}%")
    else:
        print("[2/3] Q-Learning model not found — skipping")
        results['Q-Learning'] = {'avg_reward': 0, 'shortages': 0,
                                  'renewable_pct': 0, 'wastes': 0, 'avg_cost': 0}

    # ── 3. Rule-Based Agent ───────────────────────────────────────
    print("\n[3/3] Evaluating Rule-Based Heuristic...")
    rule_agent = RuleBasedAgent()
    results['Rule-Based'] = evaluate_agent(rule_agent, env, args.episodes,
                                           is_rule_based=True)
    print(f"  ✓ Avg Reward: {results['Rule-Based']['avg_reward']:.2f} | "
          f"Shortages: {results['Rule-Based']['shortages']:.1f} | "
          f"Renewable: {results['Rule-Based']['renewable_pct']:.1f}%")

    # ── Summary Table ─────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  {'Agent':<15} {'Avg Reward':>11} {'Blackouts':>10} "
          f"{'Renewable%':>11} {'Avg Cost$':>10}")
    print("  " + "-" * 61)
    for name, r in results.items():
        print(f"  {name:<15} {r['avg_reward']:>11.2f} "
              f"{r['shortages']:>10.1f} "
              f"{r['renewable_pct']:>10.1f}% "
              f"{r['avg_cost']:>10.2f}")
    print("=" * 65)

    # Performance improvement over rule-based
    if results['DQN']['avg_reward'] != 0 and results['Rule-Based']['avg_reward'] != 0:
        improvement = ((results['DQN']['avg_reward'] - results['Rule-Based']['avg_reward'])
                       / abs(results['Rule-Based']['avg_reward']) * 100)
        print(f"\n  📈 DQN improvement over Rule-Based: {improvement:+.1f}%")

    # Save results
    os.makedirs('outputs', exist_ok=True)
    save_results = {k: {kk: vv for kk, vv in v.items() if kk != 'all_rewards'}
                    for k, v in results.items()}
    with open('outputs/comparison_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("  Results saved to outputs/comparison_results.json")

    # Plot comparison
    valid_results = {k: v for k, v in results.items() if v['avg_reward'] != 0}
    if valid_results:
        viz = Visualizer()
        viz.plot_comparison(valid_results, save=True)
        print("  Comparison chart saved to outputs/comparison.png")

    return results


if __name__ == '__main__':
    args = parse_args()
    compare(args)
