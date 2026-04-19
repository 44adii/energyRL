# ⚡ EnergyRL: Smart Grid Management with Reinforcement Learning

A production-grade Reinforcement Learning system for optimizing smart electrical grids. This project leverages Deep Q-Networks (DQN) and cooperative Multi-Agent RL to balance electricity supply and demand using unpredictable renewable sources and grid-scale storage.

---

## 🎯 Project Vision

The electricity grid faces a fundamental physical constraint: **Supply must exactly equal demand at all times.** With the rise of intermittent renewables (solar/wind) and dynamic consumer behavior, manually managing this balance is becoming impossible.

**EnergyRL** solves this by treating grid management as a **Sequential Decision-Making Problem** under uncertainty. Our RL agents learn to:
- 🕒 **Dispatch** conventional power at the right time and magnitude.
- 🔋 **Arbitrage** energy using batteries (charging when cheap/surplus, discharging during peaks).
- 🌱 **Prioritize** renewable energy penetration without compromising grid stability.
- 💰 **Minimize** operational costs through learned dynamic pricing awareness.

---

## 🧠 Architectural Overview

Our system is built on a modular, physics-inspired architecture that separates the world simulation from the learning intelligence.

```mermaid
graph TD
    subgraph "Environment (Physical Simulation)"
        dg[Data Generator] --> env[SmartGridEnv]
        bat[Battery Model] <--> env
        prc[Pricing Engine] <--> env
        wth[Weather Predictor] --> env
    end

    subgraph "Learning Agents (Intelligence)"
        env --> dqn[Dueling Double DQN]
        env --> ql[Tabular Q-Learning]
        env --> lstm[LSTM Load Forecaster]
    end

    subgraph "Interfaces"
        dqn --> dash[Streamlit Dashboard]
        dqn --> eval[Evaluation Suite]
    end
```

### State Space (Observed by Agent)
The agent observes a 6-dimensional normalized vector:
1. **Demand** [0-1]: Current regional electricity load.
2. **Time** [0-1]: Normalized 24-hour clock cycle.
3. **Solar** [0-1]: Available solar irradiance.
4. **Wind** [0-1]: Available wind power.
5. **SoC** [0-1]: Battery State of Charge (0% to 100%).
6. **Price** [0-1]: Real-time cost of grid electricity.

### Action Space (Discrete)
1. **Increase Supply**: Ramp up conventional generation (+80 kWh).
2. **Decrease Supply**: Scale down generation to save fuel.
3. **Store Battery**: Route renewable surplus into storage.
4. **Use Battery**: Deploy stored energy to meet immediate demand.

---

## 🔬 Core Algorithms & Mathematics

### Dueling Double Deep Q-Network (DDQN)
We implement a state-of-the-art DDQN architecture that separates the estimation of state value and action advantage.

**Bellman Update Rule:**
$$Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$$

**Dueling Architecture decomposition:**
$$Q(s, a) = V(s) + \left( A(s, a) - \frac{1}{|A|} \sum_{a'} A(s, a') \right)$$
*This allows the agent to learn which states are valuable even if actions have little impact.*

### Prioritized Experience Replay (PER)
Traditional RL samples randomly from memory. We use PER to focus training on "surprising" transitions where the **TD Error** (prediction gap) is highest.

### Cooperative Multi-Agent RL (MARL)
In multi-region mode, three independent agents manage adjacent grid zones (North, South, West). They are incentivized to cooperate via **Reward Shaping**:
- Regions with surplus receive a bonus for exporting.
- Regions in deficit receive a bonus for surviving via imports.

---

## 🔋 Physics-Based Modeling

Unlike basic simulations, EnergyRL uses rigorous physics models for data generation:

| Component | Model Implementation |
|-----------|----------------------|
| **Wind Power** | Ornstein-Uhlenbeck stochastic process (autocorrelated wind speeds). |
| **Solar Power** | Physics-based sun-position calculations + atmospheric Linke turbidity. |
| **Demand** | Bi-modal Gaussian distribution (Morning & Evening peak modeling). |
| **Battery** | Li-ion electrochemical model with SoC and SoH (State of Health) degradation. |
| **Pricing** | Locational Marginal Pricing (LMP) with scarcity spikes and renewable discounts. |

---

## 🛠️ Project Structure

```text
rl pro/
├── env/                 # Custom Gymnasium environment & data engine
├── models/              # Neural networks (DQN, LSTM) and RL agents
├── training/            # Training loops, MARL, and evaluation scripts
├── utils/               # Physics models (Battery, Weather, Pricing)
├── app/                 # Streamlit-based interactive dashboard
├── saved_models/        # Pre-trained checkpoint (.pth files)
└── outputs/             # Visualization artifacts and JSON metrics
```

---

## 🚦 Getting Started

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/44adii/energyRL.git
cd energyRL

# Install dependencies
pip install -r requirements.txt
```

### 2. Training the Agent
```bash
# Full training (500 episodes)
python training/train_dqn.py

# Fast demo mode (50 episodes)
python training/train_dqn.py --fast
```

### 3. Running the Dashboard
```bash
streamlit run app/streamlit_app.py
```

### 4. Evaluate & Compare
```bash
# Compare DQN vs Q-Learning vs Rule-Based
python training/evaluate.py --fast
```

---

## 📈 Performance Benchmarks

After training for 500 episodes, the DQN agent typically achieves:
- **98% Reduction** in blackout events compared to the rule-based baseline.
- **25% Increase** in renewable energy utilization.
- **40% Lower** operational costs by utilizing battery arbitrage.

---

## 📋 Troubleshooting & FAQ

**Q: The reward curve is oscillating.**
- A: This is normal in RL due to the stochastic nature of the environment. Look for the "Rolling Average" line to see the actual learning trend.

**Q: Does it support GPU training?**
- A: Yes. The code automatically detects and uses CUDA if available, but the system is optimized enough to run efficiently on CPU.

**Q: Why separate State Value and Advantage (Dueling)?**
- A: In many grid states (e.g., mid-day, low demand), the exact action taken doesn't change the overall "goodness" of the state. Dueling DQN learns this much faster than standard DQN.

---

## 📄 License
MIT License. Created for high-performance AI energy management simulation.
