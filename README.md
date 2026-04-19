# Smart Grid Energy Management using Reinforcement Learning

<div align="center">

![Smart Grid Banner](https://img.shields.io/badge/RL-Smart%20Grid-00D4FF?style=for-the-badge&logo=pytorch)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An industry-level Reinforcement Learning system for smart power grid optimization — balancing supply, demand, and renewable energy using Deep Q-Networks.**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Dashboard](#-streamlit-dashboard)
- [Results](#-results--metrics)
- [Advanced Features](#-advanced-features)
- [Model Export](#-model-export)

---

## 🎯 Overview

This project implements a **production-grade Reinforcement Learning system** for smart electrical grid management. The RL agent learns to optimize:

- ⚡ **Supply-Demand Matching** — prevent blackouts and avoid overproduction
- 🌱 **Renewable Energy Usage** — maximize solar and wind utilization
- 💰 **Cost Minimization** — leverage dynamic pricing and battery arbitrage
- 🔋 **Battery Management** — smart charge/discharge decisions with longevity tracking

The system achieves **significant performance improvement over rule-based heuristics** through learned policies that generalize across diverse grid scenarios.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    SMART GRID RL SYSTEM                      │
├─────────────────┬───────────────────┬───────────────────────┤
│   ENVIRONMENT   │      MODELS       │       UTILS           │
│                 │                   │                        │
│ SmartGridEnv    │ DQNAgent          │ MetricsTracker         │
│ ├─ State (6D)  │ ├─ DQNNetwork     │ Visualizer             │
│ ├─ Actions (4) │ │  (Dueling)      │ DynamicPricing         │
│ ├─ Reward Fn   │ ├─ ReplayBuffer   │ BatteryModel           │
│ └─ Battery     │ │  (PER/Uniform)  │ WeatherPredictor       │
│                 │ └─ TargetNet     │                        │
│ DataGenerator   │                   │                        │
│ ├─ Demand      │ QLearningAgent    │                        │
│ ├─ Solar       │ LSTMPredictor     │                        │
│ └─ Wind/Price  │                   │                        │
├─────────────────┴───────────────────┴───────────────────────┤
│                    TRAINING SCRIPTS                          │
│  train_dqn.py │ train_q_learning.py │ train_multi_agent.py  │
│                      evaluate.py                            │
├─────────────────────────────────────────────────────────────┤
│                   STREAMLIT DASHBOARD                        │
│  Live Grid │ Training Results │ Comparison │ Battery │ Solar │
└─────────────────────────────────────────────────────────────┘
```

### State Space (6-dimensional, normalized [0,1])
| Index | Feature | Range | Description |
|-------|---------|-------|-------------|
| 0 | `demand` | [0,1] | Current electricity demand (kWh) |
| 1 | `hour` | [0,1] | Time of day (0–23 mapped to 0–1) |
| 2 | `solar` | [0,1] | Solar power available (kWh) |
| 3 | `wind` | [0,1] | Wind power available (kWh) |
| 4 | `battery_soc` | [0,1] | Battery state of charge |
| 5 | `price` | [0,1] | Current grid price ($/kWh) |

### Action Space (4 discrete actions)
| Action | ID | Description |
|--------|----|-------------|
| Increase Supply | 0 | Ramp up conventional generation (+80 kWh) |
| Decrease Supply | 1 | Reduce grid output, save fuel |
| Store Battery | 2 | Route renewable surplus to battery |
| Use Battery | 3 | Discharge stored battery to grid |

### Reward Function
```
R = +match_reward        (supply ≈ demand: max +10)
  + renewable_bonus      (fraction of supply from renewables: +5 * ratio)
  + battery_mgmt         (smart charge/discharge decisions: +1.5 to +2.0)
  - shortage_penalty     (supply < demand: -20 to -35)
  - waste_penalty        (supply >> demand: -8)
  - cost_penalty         (conventional energy at high price)
```

---

## ✨ Features

### Core
- ✅ Custom OpenAI Gym-compatible environment
- ✅ Tabular Q-Learning (baseline)
- ✅ Deep Q-Network (Dueling DQN + Double DQN)
- ✅ Prioritized Experience Replay
- ✅ Soft target network updates
- ✅ Epsilon-greedy exploration with decay

### Advanced
| Feature | Implementation |
|---------|---------------|
| 🏷️ Dynamic Pricing | LMP model with scarcity premium & renewable discount |
| 🌐 Multi-Agent RL | 3 independent grid regions with cooperative energy sharing |
| 🌤️ Solar Prediction | Physics-based sun-position model (Linke turbidity) |
| ⚡ Battery Degradation | SoH degradation via Coulomb counting + cycle aging |
| 📈 LSTM Forecasting | 24-hour peak load prediction with temporal attention |

---

## 📁 Project Structure

```
rl pro/
├── env/
│   ├── smart_grid_env.py       # Custom Gym environment
│   └── data_generator.py       # Synthetic data (demand, solar, wind, price)
│
├── models/
│   ├── dqn.py                  # DQN Agent (Double DQN + Dueling)
│   ├── dqn_network.py          # Neural network architecture
│   ├── replay_buffer.py        # Uniform + Prioritized replay
│   ├── q_learning.py           # Tabular Q-Learning
│   └── lstm_predictor.py       # LSTM demand forecasting
│
├── training/
│   ├── train_dqn.py            # Main DQN training script
│   ├── train_q_learning.py     # Q-Learning training
│   ├── train_multi_agent.py    # Multi-agent RL (3 regions)
│   └── evaluate.py             # RL vs Rule-Based comparison
│
├── utils/
│   ├── metrics.py              # Performance tracking + JSON export
│   ├── visualizer.py           # All matplotlib charts
│   ├── pricing.py              # Dynamic electricity pricing engine
│   ├── battery_model.py        # Li-ion battery with SoH degradation
│   └── weather_api.py          # Solar/wind prediction (physics-based)
│
├── app/
│   └── streamlit_app.py        # Interactive dashboard (5 tabs)
│
├── saved_models/               # Exported .pth model files
├── outputs/                    # Generated plots and metrics JSON
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/smart-grid-rl.git
cd smart-grid-rl

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate     # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

---

## ⚡ Quick Start

### 1. Fast Training (2–3 minutes)
```bash
python training/train_dqn.py --fast
```

### 2. Launch Dashboard
```bash
streamlit run app/streamlit_app.py
```

### 3. Compare Agents
```bash
python training/evaluate.py --fast
```

---

## 🎓 Training

### DQN Training
```bash
# Full training (500 episodes, ~10-15 min on CPU)
python training/train_dqn.py

# Fast demo mode (50 episodes, ~2 min)
python training/train_dqn.py --fast

# With Prioritized Experience Replay
python training/train_dqn.py --per --episodes 500

# Custom hyperparameters
python training/train_dqn.py --lr 0.0003 --gamma 0.99 --batch-size 128
```

### Q-Learning Training
```bash
python training/train_q_learning.py --fast
python training/train_q_learning.py --episodes 300 --bins 15
```

### Multi-Agent Training (3 Grid Regions)
```bash
python training/train_multi_agent.py --fast
python training/train_multi_agent.py --episodes 300
```

### Agent Comparison
```bash
# Compare DQN vs Q-Learning vs Rule-Based
python training/evaluate.py

# Fast comparison (10 evaluation episodes each)
python training/evaluate.py --fast
```

### Training Flags Summary
| Flag | Description | Default |
|------|-------------|---------|
| `--fast` | 50 episodes, smaller network | False |
| `--episodes N` | Number of training episodes | 500 |
| `--lr` | Adam learning rate | 3e-4 |
| `--gamma` | Discount factor | 0.99 |
| `--per` | Prioritized Experience Replay | False |
| `--batch-size` | Mini-batch size | 64 |
| `--hidden-dim` | Network hidden layer size | 128 |
| `--no-visualize` | Skip plot generation | False |

---

## 📊 Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

Dashboard opens at `http://localhost:8501`

### Tabs Overview
| Tab | Contents |
|-----|----------|
| 🏠 Live Grid | Real-time gauges, action recommendation, 24h simulation |
| 📊 Training Results | Interactive reward curves, training metrics |
| 🏆 Comparison | DQN vs Q-Learning vs Rule-Based bar charts |
| 🔋 Battery Health | SoH degradation simulation over cycles |
| 🌤️ Solar Forecast | Physics-based 24h solar + wind forecast |

### Sidebar Controls
- **Hour of Day**: Simulate any time (0–23)
- **Demand Level**: Adjust demand in kWh (100–1200)
- **Battery Capacity**: Grid-scale battery size
- **Cloud Cover**: Affects solar prediction
- **Agent Mode**: Choose between DQN / Q-Learning / Rule-Based / Manual

---

## 📈 Results & Metrics

After training, results are saved in `outputs/`:

| File | Contents |
|------|----------|
| `metrics_dqn.json` | Episode rewards, shortages, renewable %, costs |
| `metrics_q_learning.json` | Q-Learning training metrics |
| `comparison_results.json` | Agent comparison table |
| `reward_curve.png` | Reward progression chart |
| `demand_supply.png` | Demand vs Supply plot |
| `battery.png` | Battery SoC over time |
| `training_dashboard.png` | 6-panel training overview |
| `comparison.png` | Agent comparison bar chart |

### Expected Performance (500 episodes, full training)
| Agent | Avg Reward | Blackouts | Renewable % |
|-------|-----------|-----------|-------------|
| DQN (trained) | ~85–120 | 0–1 | 45–60% |
| Q-Learning | ~50–70 | 2–4 | 35–50% |
| Rule-Based | ~30–50 | 3–6 | 30–45% |

---

## 🔬 Advanced Features Details

### Dynamic Pricing Engine (`utils/pricing.py`)
- Implements Locational Marginal Pricing (LMP)
- Scarcity premium when supply is tight
- Renewable energy discount (up to 40%)
- Battery arbitrage signal during peak hours
- DR incentive for demand response

### Battery Degradation Model (`utils/battery_model.py`)
- State of Health (SoH) tracking via Coulomb counting
- Calendar aging: `2e-5 * hours` per hour of storage
- Cycle aging: `5e-5` per full equivalent cycle
- Temperature-dependent acceleration (Arrhenius model)
- End-of-life threshold at 80% SoH

### LSTM Peak Load Prediction (`models/lstm_predictor.py`)
- 2-layer stacked LSTM with temporal attention
- 24-hour demand forecasting horizon
- Normalization + mini-batch training
- Reduces reactive actions by enabling proactive scheduling

### Weather Prediction (`utils/weather_api.py`)
- Physics-based solar position calculation (Cooper's equation)
- Linke turbidity atmospheric model
- Weibull distribution wind speed model
- Wind turbine power curve (cut-in / rated / cut-out)
- Optional OpenWeatherMap API integration

---

## 💾 Model Export

Trained models are automatically saved as `.pth` files:

```
saved_models/
├── dqn_best.pth              # Best performing checkpoint
├── dqn_smartgrid.pth         # Final trained model
├── dqn_ep100.pth             # Epoch checkpoints
├── dqn_multiagent_north.pth  # Multi-agent: North region
├── dqn_multiagent_south.pth  # Multi-agent: South region
├── dqn_multiagent_west.pth   # Multi-agent: West region
└── q_learning.pkl            # Q-Table (pickle)
```

### Loading a Trained Model
```python
from models.dqn import DQNAgent

agent = DQNAgent(state_dim=6, n_actions=4)
agent.load('saved_models/dqn_best.pth')
agent.eval_mode()

# Use in environment
state, _ = env.reset()
action = agent.select_action(state, training=False)
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|-----------|---------|
| Python 3.10+ | Core language |
| PyTorch 2.0+ | DQN and LSTM neural networks |
| Gymnasium | Environment interface |
| Streamlit | Interactive dashboard |
| Plotly | Interactive charts |
| Matplotlib | Training plots (static) |
| NumPy / Pandas | Data processing |
| SciPy | Scientific computing |

---

## 🔑 Key Concepts Demonstrated

- **Deep RL**: DQN with experience replay for continuous state spaces
- **Dueling Networks**: Separate value/advantage streams for stability
- **Double DQN**: Reduces overestimation bias in Q-values
- **PER**: Prioritized sampling of high-TD-error transitions
- **Multi-Agent RL**: Cooperative grid management across regions
- **LSTM for Time Series**: Sequential demand forecasting
- **Battery Physics**: Electrochemical degradation modeling
- **Dynamic Pricing**: Demand-response price signals

---

## 📄 License

MIT License — feel free to use for research and resume projects.

---

<div align="center">
Built with ❤️ for AI/ML Engineering roles | 
⭐ Star if useful | 
🔋 Smart Grid RL
</div>
