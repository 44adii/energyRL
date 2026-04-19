"""
Battery Degradation Model
==========================
Models real-world lithium-ion battery aging using:
  - Coulomb counting for State of Charge (SoC)
  - Cycle-based State of Health (SoH) degradation
  - Temperature-dependent capacity fade

Based on simplified versions of the SEI growth model used in
battery management systems (BMS) research.
"""

import numpy as np


class BatteryModel:
    """
    Realistic lithium-ion battery model with degradation tracking.

    Parameters
    ----------
    capacity_kwh : float
        Nominal capacity in kWh (default 200 kWh for grid-scale)
    max_charge_rate : float
        Maximum charge/discharge rate in kW (C-rate based)
    initial_soh : float
        Initial State of Health [0, 1] (1.0 = brand new)
    """

    def __init__(self,
                 capacity_kwh: float = 200.0,
                 max_charge_rate: float = 50.0,
                 initial_soh: float = 1.0,
                 efficiency: float = 0.92):
        self.nominal_capacity = capacity_kwh     # Design capacity (kWh)
        self.max_charge_rate = max_charge_rate   # Max power in/out (kW per step)
        self.SoH = initial_soh                   # State of Health [0,1]
        self.efficiency = efficiency             # Round-trip efficiency

        # Current state
        self.SoC = 0.5                           # Start at 50% charge
        self.cycle_count = 0.0                   # Full equivalent cycles
        self.total_energy_throughput = 0.0       # kWh processed (aging metric)
        self.temperature = 25.0                  # Ambient temperature °C

        # Degradation parameters (calibrated to typical NMC chemistry)
        self.calendar_fade_rate = 2e-5           # per hour of storage
        self.cycle_fade_rate = 5e-5              # per full equivalent cycle
        self.soh_end_of_life = 0.80              # 80% = end-of-life threshold

        # History for visualization
        self.soc_history = []
        self.soh_history = []
        self.cycle_history = []

    @property
    def effective_capacity(self) -> float:
        """Actual usable capacity accounting for degradation."""
        return self.nominal_capacity * self.SoH

    @property
    def charge_kwh(self) -> float:
        """Current stored energy in kWh."""
        return self.SoC * self.effective_capacity

    @property
    def is_end_of_life(self) -> bool:
        """Check if battery has reached end-of-life."""
        return self.SoH <= self.soh_end_of_life

    def charge(self, power_kw: float, duration_h: float = 1.0) -> float:
        """
        Charge the battery with given power for given duration.

        Args:
            power_kw: Charging power (positive = charge, negative = discharge)
            duration_h: Duration in hours (default 1 hour per step)

        Returns:
            actual_energy_kw: Actual energy stored (accounting for efficiency)
        """
        # Clamp to max charge rate
        power_kw = np.clip(power_kw, -self.max_charge_rate, self.max_charge_rate)
        energy_kwh = power_kw * duration_h

        if energy_kwh > 0:  # Charging
            # Charging efficiency loss
            actual_stored = energy_kwh * self.efficiency
            max_storable = (1.0 - self.SoC) * self.effective_capacity
            actual_stored = min(actual_stored, max_storable)
            self.SoC = min(1.0, self.SoC + actual_stored / self.effective_capacity)
            self.total_energy_throughput += actual_stored
        else:  # Discharging
            # Discharging efficiency loss (energy retrieved < energy drawn)
            actual_retrieved = abs(energy_kwh) / self.efficiency
            max_retrievable = self.SoC * self.effective_capacity
            actual_retrieved = min(actual_retrieved, max_retrievable)
            self.SoC = max(0.0, self.SoC - actual_retrieved / self.effective_capacity)
            self.total_energy_throughput += actual_retrieved

        # Update degradation after each operation
        self._update_degradation(duration_h)

        # Log history
        self.soc_history.append(self.SoC)
        self.soh_history.append(self.SoH)
        self.cycle_history.append(self.cycle_count)

        return actual_stored if energy_kwh > 0 else -actual_retrieved

    def _update_degradation(self, duration_h: float = 1.0):
        """
        Update State of Health using simplified degradation model:
        - Calendar aging: time-dependent fade even at rest
        - Cycle aging: throughput-dependent fade per kWh processed
        - Temperature effect: Arrhenius acceleration at high temps

        Both effects reduce SoH multiplicatively.
        """
        # Temperature acceleration factor (Arrhenius model)
        temp_factor = np.exp(0.04 * (self.temperature - 25.0))

        # Calendar fade (per hour)
        calendar_loss = self.calendar_fade_rate * duration_h * temp_factor

        # Cycle fade (per full equivalent cycle completed)
        # 1 full cycle = charge + discharge of full capacity
        delta_cycles = self.total_energy_throughput / self.nominal_capacity
        new_cycle_loss = max(0, delta_cycles - self.cycle_count) * self.cycle_fade_rate
        self.cycle_count = delta_cycles

        # Apply total degradation to SoH
        self.SoH = max(self.soh_end_of_life,
                       self.SoH - calendar_loss - new_cycle_loss)

    def get_state(self) -> dict:
        """Return current battery state as dictionary."""
        return {
            'SoC': round(self.SoC, 4),
            'SoH': round(self.SoH, 4),
            'charge_kwh': round(self.charge_kwh, 2),
            'effective_capacity_kwh': round(self.effective_capacity, 2),
            'cycle_count': round(self.cycle_count, 2),
            'is_end_of_life': self.is_end_of_life,
            'degradation_pct': round((1 - self.SoH) * 100, 2),
        }

    def reset(self, keep_degradation: bool = True):
        """
        Reset battery state for new episode.
        If keep_degradation=True, SoH persists across episodes (realistic).
        """
        self.SoC = 0.5  # Reset to 50% charge
        if not keep_degradation:
            self.SoH = 1.0
            self.cycle_count = 0.0
            self.total_energy_throughput = 0.0
        self.soc_history = []
        self.soh_history = []
        self.cycle_history = []
