"""
Visualization Module
=====================
Generates all plots and dashboards for Smart Grid RL analysis.

Charts produced:
  1. Reward curve (episode vs total reward + rolling average)
  2. Demand vs Supply (hourly)
  3. Battery SoC over time
  4. Renewable vs Non-renewable usage
  5. Action distribution heatmap
  6. Agent comparison bar chart
  7. LSTM forecast vs actual
  8. Dynamic pricing heatmap
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/Streamlit use
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from typing import List, Optional, Dict
import os


# ── Color Palette ─────────────────────────────────────────────────
COLORS = {
    'primary':    '#00D4FF',  # Cyan — main metric
    'secondary':  '#7B2FDE',  # Purple — secondary
    'renewable':  '#00FF87',  # Green — renewable energy
    'fossil':     '#FF6B35',  # Orange — fossil/conventional
    'battery':    '#FFD700',  # Gold — battery
    'warning':    '#FF4444',  # Red — shortage
    'background': '#0D1117',  # Dark background
    'grid':       '#1E2230',  # Grid lines
    'text':       '#C9D1D9',  # Text color
}

FONT_STYLE = {'family': 'DejaVu Sans', 'size': 10}


def _apply_dark_style(fig, axes):
    """Apply dark theme to matplotlib figure."""
    fig.patch.set_facecolor(COLORS['background'])
    for ax in (axes if hasattr(axes, '__iter__') else [axes]):
        ax.set_facecolor(COLORS['grid'])
        ax.tick_params(colors=COLORS['text'], labelsize=9)
        ax.xaxis.label.set_color(COLORS['text'])
        ax.yaxis.label.set_color(COLORS['text'])
        ax.title.set_color(COLORS['text'])
        for spine in ax.spines.values():
            spine.set_edgecolor(COLORS['grid'])


class Visualizer:
    """Central visualization class for all Smart Grid plots."""

    def __init__(self, output_dir: str = 'outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ─────────────────────────────────────────────────
    # 1. REWARD CURVE
    # ─────────────────────────────────────────────────

    def plot_reward_curve(self, rewards: List[float],
                          window: int = 20,
                          title: str = "Training Reward",
                          save: bool = True) -> plt.Figure:
        """Plot episode rewards with rolling average."""
        fig, ax = plt.subplots(figsize=(10, 4))
        episodes = np.arange(len(rewards))
        rolling = np.convolve(rewards, np.ones(window) / window, mode='valid')
        roll_x = np.arange(window - 1, len(rewards))

        ax.fill_between(episodes, rewards, alpha=0.2, color=COLORS['primary'])
        ax.plot(episodes, rewards, color=COLORS['primary'], alpha=0.6,
                linewidth=0.8, label='Episode Reward')
        ax.plot(roll_x, rolling, color='white', linewidth=2,
                label=f'{window}-Episode Avg')
        ax.axhline(np.max(rewards), color=COLORS['renewable'], linestyle='--',
                   linewidth=1, label=f'Best: {np.max(rewards):.1f}')
        ax.set_xlabel('Episode', fontdict=FONT_STYLE)
        ax.set_ylabel('Total Reward', fontdict=FONT_STYLE)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(fontsize=8)
        _apply_dark_style(fig, ax)
        fig.tight_layout()
        if save:
            fig.savefig(f'{self.output_dir}/reward_curve.png', dpi=130,
                        bbox_inches='tight', facecolor=COLORS['background'])
        return fig

    # ─────────────────────────────────────────────────
    # 2. DEMAND VS SUPPLY
    # ─────────────────────────────────────────────────

    def plot_demand_supply(self, hours: List[float],
                           demands: List[float],
                           supplies: List[float],
                           renewables: List[float],
                           save: bool = True) -> plt.Figure:
        """Plot hourly demand, supply, and renewable breakdown."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

        hours_arr = np.array(hours)
        demands_arr = np.array(demands)
        supplies_arr = np.array(supplies)
        renewables_arr = np.array(renewables)
        conventional = np.maximum(0, supplies_arr - renewables_arr)

        # Top: Demand vs Supply
        ax1.plot(hours_arr, demands_arr, color=COLORS['warning'],
                 linewidth=2.5, label='Demand', zorder=5)
        ax1.fill_between(hours_arr, supplies_arr, alpha=0.3,
                         color=COLORS['primary'], label='Total Supply')
        ax1.plot(hours_arr, supplies_arr, color=COLORS['primary'],
                 linewidth=2, linestyle='--')
        ax1.set_ylabel('Energy (kWh)')
        ax1.set_title('Demand vs Supply (24-hour)', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=8)

        # Shortage/excess markers
        shortage = demands_arr > supplies_arr * 1.05
        excess = supplies_arr > demands_arr * 1.3
        ax1.fill_between(hours_arr, demands_arr, supplies_arr,
                         where=shortage, color=COLORS['warning'], alpha=0.4,
                         label='Shortage ⚡')
        ax1.fill_between(hours_arr, demands_arr, supplies_arr,
                         where=excess, color=COLORS['renewable'], alpha=0.3,
                         label='Surplus')

        # Bottom: Renewable vs Conventional breakdown
        ax2.stackplot(hours_arr, renewables_arr, conventional,
                      labels=['Renewable', 'Conventional'],
                      colors=[COLORS['renewable'], COLORS['fossil']], alpha=0.8)
        ax2.set_xlabel('Hour of Day')
        ax2.set_ylabel('Energy Source (kWh)')
        ax2.set_title('Energy Mix', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=8)

        _apply_dark_style(fig, [ax1, ax2])
        fig.tight_layout()
        if save:
            fig.savefig(f'{self.output_dir}/demand_supply.png', dpi=130,
                        bbox_inches='tight', facecolor=COLORS['background'])
        return fig

    # ─────────────────────────────────────────────────
    # 3. BATTERY STATE OF CHARGE
    # ─────────────────────────────────────────────────

    def plot_battery(self, soc_history: List[float],
                     soh: float = 1.0,
                     save: bool = True) -> plt.Figure:
        """Plot battery state of charge and SoH over time."""
        fig, ax = plt.subplots(figsize=(10, 4))
        steps = np.arange(len(soc_history))
        soc = np.array(soc_history) * 100

        ax.fill_between(steps, soc, alpha=0.3, color=COLORS['battery'])
        ax.plot(steps, soc, color=COLORS['battery'], linewidth=2, label='SoC (%)')
        ax.axhline(80, color=COLORS['renewable'], linestyle=':', linewidth=1,
                   label='Ideal Upper (80%)')
        ax.axhline(20, color=COLORS['warning'], linestyle=':', linewidth=1,
                   label='Ideal Lower (20%)')
        ax.set_ylim(0, 105)
        ax.set_xlabel('Hour')
        ax.set_ylabel('State of Charge (%)')
        ax.set_title(f'Battery State of Charge | SoH: {soh*100:.1f}%',
                     fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        _apply_dark_style(fig, ax)
        fig.tight_layout()
        if save:
            fig.savefig(f'{self.output_dir}/battery.png', dpi=130,
                        bbox_inches='tight', facecolor=COLORS['background'])
        return fig

    # ─────────────────────────────────────────────────
    # 4. AGENT COMPARISON
    # ─────────────────────────────────────────────────

    def plot_comparison(self, results: Dict[str, Dict],
                        save: bool = True) -> plt.Figure:
        """
        Plot RL vs Rule-Based comparison bar charts.

        Args:
            results: {'DQN': {...metrics...}, 'Q-Learning': {...}, 'Rule-Based': {...}}
        """
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        agents = list(results.keys())
        colors = [COLORS['primary'], COLORS['secondary'], COLORS['fossil']]
        metrics = [
            ('avg_reward', 'Avg Reward', True),
            ('shortages', 'Blackout Events', False),
            ('renewable_pct', 'Renewable Usage (%)', True),
        ]

        for ax, (key, label, higher_better) in zip(axes, metrics):
            values = [results[a].get(key, 0) for a in agents]
            bars = ax.bar(agents, values, color=colors, edgecolor='white',
                          linewidth=0.5, alpha=0.85)
            ax.set_title(label, fontsize=11, fontweight='bold')
            ax.set_ylabel(label)
            # Annotate bars
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f'{val:.1f}', ha='center', va='bottom',
                        fontsize=9, color='white')
            best_idx = np.argmax(values) if higher_better else np.argmin(values)
            bars[best_idx].set_edgecolor(COLORS['renewable'])
            bars[best_idx].set_linewidth(2.5)

        _apply_dark_style(fig, axes)
        fig.suptitle('Agent Performance Comparison', fontsize=14,
                     fontweight='bold', color='white')
        fig.tight_layout()
        if save:
            fig.savefig(f'{self.output_dir}/comparison.png', dpi=130,
                        bbox_inches='tight', facecolor=COLORS['background'])
        return fig

    # ─────────────────────────────────────────────────
    # 5. ACTION HEATMAP
    # ─────────────────────────────────────────────────

    def plot_action_heatmap(self, actions: List[int],
                            hours: List[float],
                            n_episodes: int = 1,
                            save: bool = True) -> plt.Figure:
        """Plot agent action distribution as heatmap over time."""
        action_counts = np.zeros((4, 24))
        for hour, action in zip(hours, actions):
            h = int(hour) % 24
            action_counts[action, h] += 1

        fig, ax = plt.subplots(figsize=(12, 4))
        action_names = ['Increase Supply', 'Decrease Supply',
                        'Store Battery', 'Use Battery']
        im = ax.imshow(action_counts, aspect='auto', cmap='plasma',
                       interpolation='nearest')
        ax.set_yticks(range(4))
        ax.set_yticklabels(action_names, fontsize=9)
        ax.set_xticks(range(24))
        ax.set_xticklabels([f'{h:02d}' for h in range(24)], fontsize=8)
        ax.set_xlabel('Hour of Day')
        ax.set_title('Agent Action Distribution Heatmap', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Action Frequency')
        _apply_dark_style(fig, ax)
        fig.tight_layout()
        if save:
            fig.savefig(f'{self.output_dir}/action_heatmap.png', dpi=130,
                        bbox_inches='tight', facecolor=COLORS['background'])
        return fig

    # ─────────────────────────────────────────────────
    # 6. COMPREHENSIVE DASHBOARD
    # ─────────────────────────────────────────────────

    def plot_training_dashboard(self, metrics_tracker,
                                last_episode_metrics: dict,
                                save: bool = True) -> plt.Figure:
        """Generate a 2x3 comprehensive training dashboard."""
        fig = plt.figure(figsize=(18, 10))
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

        ax1 = fig.add_subplot(gs[0, :2])  # Reward curve (wide)
        ax2 = fig.add_subplot(gs[0, 2])   # Renewable %
        ax3 = fig.add_subplot(gs[1, 0])   # Shortage events
        ax4 = fig.add_subplot(gs[1, 1])   # Battery SoC
        ax5 = fig.add_subplot(gs[1, 2])   # Grid cost

        rewards = metrics_tracker.episode_rewards
        episodes = np.arange(len(rewards))
        window = min(20, len(rewards))
        rolling = np.convolve(rewards, np.ones(window) / window, mode='valid')

        # 1. Reward curve
        ax1.fill_between(episodes, rewards, alpha=0.2, color=COLORS['primary'])
        ax1.plot(episodes, rewards, color=COLORS['primary'], alpha=0.6, linewidth=0.8)
        ax1.plot(np.arange(window - 1, len(rewards)), rolling,
                 color='white', linewidth=2, label=f'{window}-Ep Avg')
        ax1.set_title('Training Reward', fontweight='bold')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.legend(fontsize=8)

        # 2. Renewable %
        ren = metrics_tracker.episode_renewable_pct
        ax2.plot(ren, color=COLORS['renewable'], linewidth=1.5)
        ax2.fill_between(range(len(ren)), ren, alpha=0.3, color=COLORS['renewable'])
        ax2.set_title('Renewable Usage %', fontweight='bold')
        ax2.set_xlabel('Episode')

        # 3. Shortages
        short = metrics_tracker.episode_shortages
        ax3.bar(range(len(short)), short, color=COLORS['warning'], alpha=0.8, width=1)
        ax3.set_title('Blackout Events / Episode', fontweight='bold')
        ax3.set_xlabel('Episode')

        # 4. Battery SoC (last episode)
        soc = last_episode_metrics.get('battery_soc', [0.5] * 24)
        ax4.plot(soc, color=COLORS['battery'], linewidth=2)
        ax4.fill_between(range(len(soc)), soc, alpha=0.3, color=COLORS['battery'])
        ax4.set_ylim(0, 1)
        ax4.set_title('Battery SoC (Last Episode)', fontweight='bold')
        ax4.set_xlabel('Hour')

        # 5. Grid cost
        costs = metrics_tracker.episode_costs
        ax5.plot(costs, color=COLORS['fossil'], linewidth=1.5)
        ax5.fill_between(range(len(costs)), costs, alpha=0.3, color=COLORS['fossil'])
        ax5.set_title('Grid Cost / Episode ($)', fontweight='bold')
        ax5.set_xlabel('Episode')

        _apply_dark_style(fig, [ax1, ax2, ax3, ax4, ax5])
        fig.suptitle('🔋 Smart Grid RL — Training Dashboard',
                     fontsize=16, fontweight='bold', color='white', y=1.02)
        if save:
            fig.savefig(f'{self.output_dir}/training_dashboard.png', dpi=130,
                        bbox_inches='tight', facecolor=COLORS['background'])
        return fig
