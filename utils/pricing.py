"""
Dynamic Pricing Optimization Engine
=====================================
Implements real-time electricity pricing optimization using:
  - Time-of-use base tariffs
  - Supply-demand balance signals
  - Renewable availability discounts
  - Demand response incentives

The pricing signal is fed back into the RL state space,
allowing the agent to learn price-aware scheduling.
"""

import numpy as np
from typing import Optional


class DynamicPricing:
    """
    Computes dynamic electricity prices based on real-time grid conditions.
    Implements a simplified Locational Marginal Pricing (LMP) model.
    """

    def __init__(self,
                 base_price: float = 0.10,      # $/kWh — off-peak rate
                 peak_multiplier: float = 3.0,  # peak price = base * multiplier
                 renewable_discount: float = 0.40):  # up to 40% discount for renewables
        self.base_price = base_price
        self.peak_multiplier = peak_multiplier
        self.renewable_discount = renewable_discount

        # Price history for analytics
        self.price_history = []
        self.hour = 0

    def compute_price(self,
                      hour: float,
                      demand: float,
                      supply: float,
                      renewable_ratio: float,
                      battery_level: float) -> float:
        """
        Compute real-time electricity price ($/kWh).

        The price signal combines:
        1. Time-of-use tariff (hour-based base rate)
        2. Scarcity premium (when demand > supply)
        3. Renewable discount (when clean energy is abundant)
        4. Demand response incentive (reduce peak via price signal)

        Args:
            hour: Current hour [0, 23]
            demand: Grid demand in kWh
            supply: Current supply in kWh
            renewable_ratio: Fraction of supply from renewables [0, 1]
            battery_level: Battery SoC [0, 1]

        Returns:
            price: Computed electricity price ($/kWh)
        """
        # 1. Time-of-Use base tariff
        tou_price = self._time_of_use_price(hour)

        # 2. Scarcity premium: price spikes when supply is tight
        balance_ratio = supply / max(demand, 1.0)
        if balance_ratio < 0.9:
            # Supply shortage → price spike (elasticity factor)
            scarcity_premium = self.base_price * (1.0 - balance_ratio) * 5.0
        elif balance_ratio > 1.2:
            # Surplus → slight discount to encourage consumption
            scarcity_premium = -self.base_price * 0.20
        else:
            scarcity_premium = 0.0

        # 3. Renewable energy discount
        # When renewables are high, reduce price to incentivize consumption
        renewable_adj = -self.renewable_discount * renewable_ratio * self.base_price

        # 4. Battery arbitrage signal
        # If battery is full during off-peak, encourage discharge (low price)
        battery_adj = 0.0
        if battery_level > 0.8 and hour >= 17:
            battery_adj = -0.02  # Encourage battery use during peak

        # Final price
        price = tou_price + scarcity_premium + renewable_adj + battery_adj
        price = np.clip(price, 0.03, 0.60)

        self.price_history.append(float(price))
        return float(price)

    def _time_of_use_price(self, hour: float) -> float:
        """Standard time-of-use tariff schedule."""
        if 22 <= hour or hour < 6:
            return self.base_price * 0.8         # Super off-peak
        elif 6 <= hour < 9:
            return self.base_price * 1.1         # Morning ramp
        elif 9 <= hour < 17:
            return self.base_price * 1.4         # Mid-peak
        elif 17 <= hour < 21:
            return self.base_price * self.peak_multiplier  # Peak
        else:
            return self.base_price * 1.2         # Evening off-peak

    def demand_response_signal(self, demand: float, threshold: float = 800.0) -> float:
        """
        Generate demand response signal.
        Returns incentive value ($/kWh) to reduce consumption during peak.
        """
        if demand > threshold:
            # DR incentive scales with excess demand
            excess_ratio = (demand - threshold) / threshold
            return min(0.15, excess_ratio * 0.20)
        return 0.0

    def compute_cost(self, energy_kwh: float, price: float) -> float:
        """Compute cost for given energy consumption."""
        return energy_kwh * price

    def get_price_forecast(self, hours: np.ndarray) -> np.ndarray:
        """Return deterministic price forecast for given hours (no noise)."""
        return np.array([self._time_of_use_price(h) for h in hours], dtype=np.float32)

    def reset(self):
        """Reset price history for new episode."""
        self.price_history = []
