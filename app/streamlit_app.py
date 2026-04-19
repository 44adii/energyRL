"""
Smart Grid Energy Management — Streamlit Dashboard
====================================================
Interactive web dashboard for the Smart Grid RL project.

Features:
  - Live 24-hour grid simulation with recommended actions
  - Real-time animated gauges (demand, supply, battery)
  - Training results visualization tabs
  - Agent performance comparison
  - Battery health monitor
  - Dynamic pricing heatmap

Run:
    streamlit run app/streamlit_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os
import json
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.smart_grid_env import SmartGridEnv, N_ACTIONS
from env.data_generator import DataGenerator
from utils.battery_model import BatteryModel
from utils.pricing import DynamicPricing
from utils.weather_api import WeatherPredictor


# ── Page Configuration ────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Grid RL Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark Theme CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0D1117 0%, #161B22 100%);
    }

    .main-header {
        background: linear-gradient(90deg, #00D4FF, #7B2FDE);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.6rem;
        font-weight: 700;
        text-align: center;
        padding: 0.5rem 0;
        letter-spacing: -0.5px;
    }

    .sub-header {
        text-align: center;
        color: #8B949E;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    .metric-card {
        background: linear-gradient(135deg, #161B22, #1E2230);
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #00D4FF;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #00D4FF;
        line-height: 1;
    }

    .metric-label {
        font-size: 0.8rem;
        color: #8B949E;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.4rem;
    }

    .action-badge {
        display: inline-block;
        padding: 0.5rem 1.2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.1rem;
        text-align: center;
        width: 100%;
        margin: 0.5rem 0;
    }

    .action-increase { background: linear-gradient(90deg, #FF6B35, #FF8C42); color: white; }
    .action-decrease { background: linear-gradient(90deg, #7B2FDE, #9B4DCA); color: white; }
    .action-store    { background: linear-gradient(90deg, #00D4FF, #0099BB); color: white; }
    .action-use      { background: linear-gradient(90deg, #FFD700, #FFA500); color: #1a1a1a; }

    .section-header {
        color: #C9D1D9;
        font-size: 1.1rem;
        font-weight: 600;
        border-bottom: 1px solid #30363D;
        padding-bottom: 0.5rem;
        margin: 1rem 0 0.8rem;
    }

    .stButton > button {
        background: linear-gradient(90deg, #00D4FF, #7B2FDE);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem 1.5rem;
        transition: opacity 0.2s;
        width: 100%;
    }

    .stButton > button:hover { opacity: 0.85; }

    .sidebar-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #00D4FF;
        margin-bottom: 1rem;
    }

    .status-ok  { color: #00FF87; }
    .status-warn { color: #FFD700; }
    .status-err  { color: #FF4444; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────
st.markdown('<p class="main-header">⚡ Smart Grid Energy Management</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Reinforcement Learning • Dynamic Pricing • Multi-Region Management</p>',
            unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-title">🎛️ Control Panel</p>', unsafe_allow_html=True)

    st.markdown("### 📍 Simulation Settings")
    hour_of_day = st.slider("⏰ Hour of Day", 0, 23, 14,
                            help="Simulated time of day (24h format)")
    demand_level = st.slider("⚡ Demand Level (kWh)", 100, 1200, 600, step=50)
    battery_capacity = st.slider("🔋 Battery Capacity (kWh)", 50, 500, 200, step=25)
    day_of_year = st.slider("📅 Day of Year", 1, 365, 180,
                            help="Affects solar intensity and seasonal patterns")

    st.markdown("---")
    st.markdown("### 🌤️ Weather Conditions")
    cloud_cover = st.slider("☁️ Cloud Cover", 0.0, 1.0, 0.3, step=0.05,
                            help="0=clear sky, 1=fully overcast")
    latitude = st.number_input("🌍 Latitude", -90.0, 90.0, 20.0, step=0.5)

    st.markdown("---")
    st.markdown("### 🤖 Agent Mode")
    agent_mode = st.selectbox("Policy Type",
                              ["DQN (Trained)", "Q-Learning (Trained)",
                               "Rule-Based Heuristic", "Manual Control"])

    if agent_mode == "Manual Control":
        manual_action = st.selectbox("Select Action", [
            "0: ↑ Increase Supply",
            "1: ↓ Decrease Supply",
            "2: 🔋 Store in Battery",
            "3: ⚡ Use Battery",
        ])
        manual_action_idx = int(manual_action[0])

    st.markdown("---")
    run_sim = st.button("▶ Run 24-Hour Simulation")
    run_full_ep = st.button("🔄 Run Full Episode (Random Policy)")

# ─────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────

@st.cache_resource
def load_env_components():
    weather = WeatherPredictor(latitude=20.0)
    pricing = DynamicPricing()
    data_gen = DataGenerator(seed=42)
    return weather, pricing, data_gen


def get_action_recommendation(state: np.ndarray, agent_mode: str) -> int:
    """Get recommended action based on selected agent mode."""
    demand_norm, hour_norm, solar_norm, wind_norm, battery_soc, price_norm = state
    demand = demand_norm * 1200
    renewable = (solar_norm + wind_norm) * 400
    hour = hour_norm * 23
    price = price_norm * 0.40

    if agent_mode == "Rule-Based Heuristic":
        if battery_soc < 0.15 and demand > 700:
            return 3  # Use battery
        if renewable > demand * 1.3 and battery_soc < 0.85:
            return 2  # Store battery
        if price > 0.22 and battery_soc > 0.4 and 17 <= hour <= 21:
            return 3  # Use battery during peak
        if demand > 850:
            return 0  # Increase supply
        if renewable > demand * 1.5:
            return 1  # Decrease supply
        if hour < 6 or hour > 22:
            return 1  # Decrease at night
        return 0  # Default: increase

    elif "DQN" in agent_mode:
        # Try to load trained DQN model
        try:
            from models.dqn import DQNAgent
            agent = DQNAgent(state_dim=6, n_actions=4)
            # Load from parent directory context
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                      'saved_models', 'dqn_best.pth')
            if os.path.exists(model_path):
                agent.load(model_path)
                agent.eval_mode()
                return agent.select_action(state, training=False)
        except Exception:
            pass
        # Fallback to rule-based if model not found
        return get_action_recommendation(state, "Rule-Based Heuristic")

    elif "Q-Learning" in agent_mode:
        try:
            from models.q_learning import QLearningAgent
            ql_agent = QLearningAgent()
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                      'saved_models', 'q_learning.pkl')
            if os.path.exists(model_path):
                ql_agent.load(model_path)
                ql_agent.epsilon = 0.0
                return ql_agent.select_action(state, training=False)
        except Exception:
            pass
        return get_action_recommendation(state, "Rule-Based Heuristic")

    return 0  # Default


ACTION_NAMES = [
    "↑ Increase Supply",
    "↓ Decrease Supply",
    "🔋 Store in Battery",
    "⚡ Use Battery",
]
ACTION_CLASSES = [
    "action-increase", "action-decrease", "action-store", "action-use"
]
ACTION_COLORS = ['#FF6B35', '#7B2FDE', '#00D4FF', '#FFD700']


def create_gauge(value, min_val, max_val, title, color, unit=""):
    """Create a Plotly gauge chart."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 13, 'color': '#C9D1D9'}},
        number={'suffix': unit, 'font': {'size': 18, 'color': color}},
        gauge={
            'axis': {'range': [min_val, max_val],
                     'tickcolor': '#8B949E', 'tickwidth': 1},
            'bar': {'color': color, 'thickness': 0.25},
            'bgcolor': '#1E2230',
            'borderwidth': 0,
            'steps': [
                {'range': [min_val, max_val * 0.33], 'color': '#0D1117'},
                {'range': [max_val * 0.33, max_val * 0.66], 'color': '#161B22'},
                {'range': [max_val * 0.66, max_val], 'color': '#1E2230'},
            ],
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=200,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Live Grid",
    "📊 Training Results",
    "🏆 Comparison",
    "🔋 Battery Health",
    "🌤️ Solar Forecast",
])

# ══════════════════════════════════════════════════════════════════
# TAB 1: LIVE GRID SIMULATION
# ══════════════════════════════════════════════════════════════════
with tab1:
    weather, pricing, data_gen = load_env_components()

    # Get real-time predictions
    solar, wind = weather.predict(hour_of_day, day_of_year, cloud_cover)
    renewable = solar + wind
    price = pricing._time_of_use_price(hour_of_day)

    # Build state vector
    battery = BatteryModel(capacity_kwh=battery_capacity)
    battery.SoC = 0.6   # Assume 60% charged
    state = np.array([
        demand_level / 1200,
        hour_of_day / 23.0,
        min(solar / 400, 1.0),
        min(wind / 400, 1.0),
        battery.SoC,
        price / 0.40,
    ], dtype=np.float32)

    # Get recommended action
    if agent_mode == "Manual Control":
        action = manual_action_idx
    else:
        action = get_action_recommendation(state, agent_mode)

    # ── Current Status Gauges ─────────────────────────────────────
    st.markdown("### 📡 Real-Time Grid Status")
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.plotly_chart(create_gauge(demand_level, 0, 1200, "Demand", "#FF6B35", " kWh"),
                        use_container_width=True, key="gauge_demand")
    with g2:
        st.plotly_chart(create_gauge(renewable, 0, 800, "Renewable", "#00FF87", " kWh"),
                        use_container_width=True, key="gauge_renewable")
    with g3:
        st.plotly_chart(create_gauge(battery.SoC * 100, 0, 100, "Battery SoC", "#FFD700", "%"),
                        use_container_width=True, key="gauge_battery")
    with g4:
        st.plotly_chart(create_gauge(price, 0.0, 0.40, "Grid Price", "#7B2FDE", " $/kWh"),
                        use_container_width=True, key="gauge_price")

    st.markdown("---")

    # ── Action Recommendation ─────────────────────────────────────
    col_action, col_info = st.columns([1, 2])
    with col_action:
        st.markdown("### 🤖 Recommended Action")
        st.markdown(
            f'<div class="action-badge {ACTION_CLASSES[action]}">'
            f'{ACTION_NAMES[action]}</div>',
            unsafe_allow_html=True
        )
        # Reasoning
        st.markdown("**Why this action?**")
        reasoning = {
            0: "Demand is high relative to current supply. Increasing generation prevents potential shortages.",
            1: "Renewable supply exceeds demand. Reducing conventional generation saves cost and avoids waste.",
            2: "Renewable energy surplus available. Storing excess in battery for later peak use.",
            3: "Battery has stored charge. Deploying battery energy during this high-demand/price period.",
        }
        st.info(reasoning[action])

    with col_info:
        st.markdown("### 📋 Grid State Summary")
        metrics_df = pd.DataFrame({
            'Parameter': ['Hour', 'Demand', 'Solar', 'Wind', 'Renewable Total',
                          'Battery SoC', 'Grid Price', 'Agent Mode'],
            'Value': [
                f'{hour_of_day:02d}:00',
                f'{demand_level:.0f} kWh',
                f'{solar:.1f} kWh',
                f'{wind:.1f} kWh',
                f'{renewable:.1f} kWh ({renewable/max(demand_level,1)*100:.0f}% of demand)',
                f'{battery.SoC*100:.0f}%',
                f'${price:.3f}/kWh',
                agent_mode,
            ]
        })
        st.dataframe(metrics_df.set_index('Parameter'),
                     use_container_width=True,
                     height=280)

    # ── 24-Hour Simulation ────────────────────────────────────────
    if run_sim or run_full_ep:
        st.markdown("---")
        st.markdown("### 🔄 24-Hour Simulation Results")

        with st.spinner("Running simulation..."):
            env = SmartGridEnv(battery_capacity=battery_capacity, seed=42)
            state_obs, _ = env.reset()
            hours, demands, supplies, renewables_list = [], [], [], []
            soc_list, price_list, actions_list, rewards_list = [], [], [], []

            # Run episode
            for h in range(24):
                if run_full_ep:
                    act = env.action_space.sample()  # Random
                elif agent_mode == "Manual Control":
                    act = manual_action_idx
                else:
                    act = get_action_recommendation(state_obs, agent_mode)

                state_obs, reward, terminated, _, info = env.step(act)
                hours.append(info['hour'])
                demands.append(info['demand'])
                supplies.append(info['supply'])
                renewables_list.append(info['renewable'])
                soc_list.append(info['battery_soc'])
                price_list.append(info['price'])
                actions_list.append(act)
                rewards_list.append(reward)
                if terminated:
                    break

        # ── Plot: Demand vs Supply ────────────────────────────────
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('⚡ Demand vs Supply', '🔋 Battery State of Charge',
                            '🏷️ Dynamic Grid Pricing'),
            vertical_spacing=0.1,
        )

        # Demand vs Supply
        fig.add_trace(go.Scatter(
            x=hours, y=demands, name='Demand',
            line=dict(color='#FF6B35', width=2.5),
            fill='tozeroy', fillcolor='rgba(255,107,53,0.1)',
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=hours, y=supplies, name='Supply',
            line=dict(color='#00D4FF', width=2.5, dash='dash'),
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=hours, y=renewables_list, name='Renewable',
            marker_color='rgba(0,255,135,0.6)',
        ), row=1, col=1)

        # Battery SoC
        fig.add_trace(go.Scatter(
            x=hours, y=[s * 100 for s in soc_list], name='Battery SoC',
            line=dict(color='#FFD700', width=2),
            fill='tozeroy', fillcolor='rgba(255,215,0,0.15)',
        ), row=2, col=1)
        fig.add_hline(y=80, line_dash="dot", line_color="#00FF87",
                      annotation_text="Upper Limit", row=2, col=1)
        fig.add_hline(y=20, line_dash="dot", line_color="#FF4444",
                      annotation_text="Lower Limit", row=2, col=1)

        # Pricing
        fig.add_trace(go.Bar(
            x=hours, y=price_list, name='Price',
            marker=dict(
                color=price_list,
                colorscale='Plasma',
                showscale=True,
                colorbar=dict(title='$/kWh', len=0.3, y=0.1),
            ),
        ), row=3, col=1)

        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(13,17,23,0.8)',
            font=dict(color='#C9D1D9', family='Inter'),
            height=700,
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=11)),
            showlegend=True,
        )
        for i in range(1, 4):
            fig.update_xaxes(gridcolor='#1E2230', row=i, col=1)
            fig.update_yaxes(gridcolor='#1E2230', row=i, col=1)

        st.plotly_chart(fig, use_container_width=True)

        # ── Episode Stats ──────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Reward", f"{sum(rewards_list):.1f}")
        c2.metric("Avg Renewable", f"{np.mean(renewables_list):.0f} kWh",
                  f"{np.mean(renewables_list)/np.mean(demands)*100:.0f}%")
        c3.metric("Blackout Events", env.episode_metrics['shortages'])
        c4.metric("Energy Wasted", env.episode_metrics['wastes'])

        # Action breakdown
        st.markdown("**Agent Action Distribution**")
        action_counts = [actions_list.count(i) for i in range(4)]
        fig_actions = px.pie(
            values=action_counts,
            names=ACTION_NAMES,
            color_discrete_sequence=ACTION_COLORS,
            hole=0.5,
        )
        fig_actions.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#C9D1D9'),
            height=300,
            showlegend=True,
        )
        st.plotly_chart(fig_actions, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# TAB 2: TRAINING RESULTS
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📈 Training Results")

    metrics_path_dqn = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), 'outputs', 'metrics_dqn.json')
    metrics_path_ql = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), 'outputs', 'metrics_q_learning.json')

    loaded_any = False
    for path, label, color in [
        (metrics_path_dqn, 'DQN', '#00D4FF'),
        (metrics_path_ql, 'Q-Learning', '#7B2FDE'),
    ]:
        if os.path.exists(path):
            with open(path) as f:
                metrics = json.load(f)
            rewards = metrics.get('episode_rewards', [])
            if rewards:
                loaded_any = True
                window = min(20, len(rewards))
                rolling = np.convolve(rewards, np.ones(window)/window, mode='valid')

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=rewards, mode='lines', name='Episode Reward',
                    line=dict(color=color, width=1), opacity=0.5))
                fig.add_trace(go.Scatter(
                    y=rolling, mode='lines', name=f'{window}-Ep Rolling Avg',
                    line=dict(color='white', width=2.5)))
                fig.update_layout(
                    title=f'{label} Training Reward',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(13,17,23,0.8)',
                    font=dict(color='#C9D1D9'),
                    height=360,
                    xaxis=dict(title='Episode', gridcolor='#1E2230'),
                    yaxis=dict(title='Total Reward', gridcolor='#1E2230'),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Stats
                col1, col2, col3 = st.columns(3)
                col1.metric(f"{label} Best Reward", f"{max(rewards):.1f}")
                col2.metric(f"{label} Final Avg", f"{np.mean(rewards[-20:]):.1f}")
                col3.metric(f"Episodes", f"{len(rewards)}")

    if not loaded_any:
        st.info("""
        📭 **No training data found yet.**

        Run training first:
        ```bash
        # Fast mode (50 episodes, ~2 min)
        python training/train_dqn.py --fast

        # Full training (500 episodes, ~15 min)
        python training/train_dqn.py
        ```
        """)

# ══════════════════════════════════════════════════════════════════
# TAB 3: AGENT COMPARISON
# ══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🏆 Agent Comparison: DQN vs Q-Learning vs Rule-Based")

    comp_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), 'outputs', 'comparison_results.json')

    if os.path.exists(comp_path):
        with open(comp_path) as f:
            comp_data = json.load(f)

        agents_list = list(comp_data.keys())
        metrics_keys = [
            ('avg_reward', 'Average Reward', True, '#00D4FF'),
            ('shortages', 'Blackout Events (↓ better)', False, '#FF6B35'),
            ('renewable_pct', 'Renewable Usage (%)', True, '#00FF87'),
            ('avg_cost', 'Average Grid Cost ($)', False, '#7B2FDE'),
        ]

        for metric_key, metric_label, higher_better, bar_color in metrics_keys:
            values = [comp_data[a].get(metric_key, 0) for a in agents_list]
            fig = go.Figure(go.Bar(
                x=agents_list, y=values,
                marker=dict(
                    color=[bar_color if (higher_better and v == max(values)) or
                           (not higher_better and v == min(values))
                           else '#1E2230' for v in values],
                    line=dict(color='#30363D', width=1),
                ),
                text=[f'{v:.1f}' for v in values],
                textposition='outside',
                textfont=dict(color='white'),
            ))
            fig.update_layout(
                title=metric_label,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(13,17,23,0.8)',
                font=dict(color='#C9D1D9'),
                height=300,
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Summary table
        st.markdown("### 📊 Performance Summary")
        rows = []
        for agent in agents_list:
            d = comp_data[agent]
            rows.append({
                'Agent': agent,
                'Avg Reward': f"{d.get('avg_reward',0):.2f}",
                'Blackouts': f"{d.get('shortages',0):.1f}",
                'Renewable %': f"{d.get('renewable_pct',0):.1f}%",
                'Avg Cost $': f"{d.get('avg_cost',0):.2f}",
            })
        st.dataframe(pd.DataFrame(rows).set_index('Agent'), use_container_width=True)

    else:
        st.info("""
        📭 **No comparison results found.**

        Run the evaluation script first:
        ```bash
        python training/evaluate.py --fast
        ```
        """)

# ══════════════════════════════════════════════════════════════════
# TAB 4: BATTERY HEALTH
# ══════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🔋 Battery State of Health Monitor")

    bat_model = BatteryModel(capacity_kwh=battery_capacity)

    # Simulate battery aging over time
    n_cycles = st.slider("Simulate Cycles", 0, 500, 100, step=10)

    soh_history = [bat_model.SoH]
    soc_sim = []

    # Simulate charge/discharge cycles
    for cycle in range(n_cycles):
        # Charge to ~80%
        charge_steps = 8
        for _ in range(charge_steps):
            bat_model.charge(bat_model.max_charge_rate * 0.5)
            soc_sim.append(bat_model.SoC)
        # Discharge to ~20%
        discharge_steps = 8
        for _ in range(discharge_steps):
            bat_model.charge(-bat_model.max_charge_rate * 0.5)
            soc_sim.append(bat_model.SoC)
        soh_history.append(bat_model.SoH)

    # SoH degradation plot
    fig_soh = go.Figure()
    fig_soh.add_trace(go.Scatter(
        y=soh_history, x=list(range(len(soh_history))),
        mode='lines+markers',
        name='State of Health',
        line=dict(color='#00FF87', width=2.5),
        fill='tozeroy', fillcolor='rgba(0,255,135,0.1)',
        marker=dict(size=3),
    ))
    fig_soh.add_hline(y=0.80, line_dash='dash', line_color='#FF4444',
                      annotation_text='End of Life (80%)')
    fig_soh.update_layout(
        title='Battery State of Health Over Cycles',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0.8)',
        font=dict(color='#C9D1D9'),
        height=350,
        xaxis=dict(title='Cycle #', gridcolor='#1E2230'),
        yaxis=dict(title='SoH', range=[0.75, 1.02], gridcolor='#1E2230'),
    )
    st.plotly_chart(fig_soh, use_container_width=True)

    state_info = bat_model.get_state()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current SoH", f"{state_info['SoH']*100:.1f}%",
              f"-{state_info['degradation_pct']:.1f}% degraded")
    c2.metric("Effective Capacity", f"{state_info['effective_capacity_kwh']:.0f} kWh")
    c3.metric("Cycle Count", f"{state_info['cycle_count']:.0f}")
    c4.metric("End of Life?", "⚠️ Yes" if state_info['is_end_of_life'] else "✅ No")

# ══════════════════════════════════════════════════════════════════
# TAB 5: SOLAR FORECAST
# ══════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 🌤️ 24-Hour Solar & Wind Power Forecast")

    wp = WeatherPredictor(latitude=latitude)
    solar_24h, wind_24h = wp.predict_24h_forecast(day_of_year=day_of_year)
    hours_24 = list(range(24))

    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(
        x=hours_24, y=solar_24h,
        name='☀️ Solar',
        line=dict(color='#FFD700', width=2.5),
        fill='tozeroy', fillcolor='rgba(255,215,0,0.15)',
    ))
    fig_forecast.add_trace(go.Scatter(
        x=hours_24, y=wind_24h,
        name='💨 Wind',
        line=dict(color='#00D4FF', width=2.5),
        fill='tozeroy', fillcolor='rgba(0,212,255,0.1)',
    ))
    fig_forecast.add_trace(go.Scatter(
        x=hours_24, y=solar_24h + wind_24h,
        name='⚡ Total Renewable',
        line=dict(color='#00FF87', width=2, dash='dash'),
    ))
    fig_forecast.update_layout(
        title=f'24-Hour Renewable Forecast — Day {day_of_year}, Lat {latitude:.1f}°',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0.8)',
        font=dict(color='#C9D1D9'),
        height=420,
        xaxis=dict(title='Hour of Day', gridcolor='#1E2230', dtick=2),
        yaxis=dict(title='Power (kWh)', gridcolor='#1E2230'),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    # Forecast table
    forecast_df = pd.DataFrame({
        'Hour': [f'{h:02d}:00' for h in hours_24],
        'Solar (kWh)': np.round(solar_24h, 1),
        'Wind (kWh)': np.round(wind_24h, 1),
        'Total Renewable (kWh)': np.round(solar_24h + wind_24h, 1),
    })
    col_info, col_table = st.columns([1, 2])
    with col_info:
        st.metric("Peak Solar Hour",
                  f"{np.argmax(solar_24h):02d}:00",
                  f"{max(solar_24h):.0f} kWh peak")
        st.metric("Avg Wind Power",
                  f"{np.mean(wind_24h):.0f} kWh/h")
        st.metric("Total Daily Renewable",
                  f"{(solar_24h+wind_24h).sum():.0f} kWh")
    with col_table:
        st.dataframe(forecast_df.set_index('Hour'), height=400, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#8B949E; font-size:0.85rem;">'
    '⚡ Smart Grid Energy Management | Built with Reinforcement Learning + Streamlit | '
    'Model: Dueling DQN • LSTM • Multi-Agent RL'
    '</p>',
    unsafe_allow_html=True
)
