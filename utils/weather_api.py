"""
Weather & Solar Prediction Utility
=====================================
Provides solar irradiance and wind speed predictions using:
  1. Synthetic physics-based model (default — no API key required)
  2. Optional OpenWeatherMap API integration (if key provided)

The synthetic model uses:
  - Solar position calculation (declination, hour angle)
  - Atmospheric clearness index
  - Seasonal and latitude adjustments
"""

import numpy as np
import math
from typing import Optional, Tuple


class WeatherPredictor:
    """
    Predicts solar and wind energy availability.

    Usage (synthetic, default):
        predictor = WeatherPredictor()
        solar, wind = predictor.predict(hour=13, day_of_year=180)

    Usage (with API key — optional):
        predictor = WeatherPredictor(api_key="YOUR_KEY", lat=28.6, lon=77.2)
        solar, wind = predictor.predict_from_api()
    """

    def __init__(self,
                 api_key: Optional[str] = None,
                 latitude: float = 20.0,    # Default: central India (~20°N)
                 longitude: float = 78.0,
                 panel_efficiency: float = 0.18,    # 18% solar panel efficiency
                 panel_area_m2: float = 1000.0,     # 1000 m² panel array
                 turbine_capacity_kw: float = 300.0):  # Wind farm capacity
        self.api_key = api_key
        self.latitude = latitude
        self.longitude = longitude
        self.panel_efficiency = panel_efficiency
        self.panel_area_m2 = panel_area_m2
        self.turbine_capacity_kw = turbine_capacity_kw

        self._rng = np.random.default_rng(12345)

    # ─────────────────────────────────────────────────────────────
    # SYNTHETIC SOLAR MODEL
    # ─────────────────────────────────────────────────────────────

    def solar_declination(self, day_of_year: int) -> float:
        """
        Calculate solar declination angle (degrees).
        Uses Cooper's equation: δ = 23.45 * sin(360/365 * (284 + N))
        """
        return 23.45 * math.sin(math.radians(360 / 365 * (284 + day_of_year)))

    def hour_angle(self, hour: float) -> float:
        """Convert local solar time to hour angle (degrees). Solar noon = 0°."""
        return 15.0 * (hour - 12.0)

    def solar_elevation(self, hour: float, day_of_year: int) -> float:
        """
        Calculate solar elevation angle (degrees above horizon).
        Uses spherical trigonometry formula.
        """
        lat_rad = math.radians(self.latitude)
        dec_rad = math.radians(self.solar_declination(day_of_year))
        ha_rad = math.radians(self.hour_angle(hour))

        sin_elevation = (math.sin(lat_rad) * math.sin(dec_rad) +
                         math.cos(lat_rad) * math.cos(dec_rad) * math.cos(ha_rad))
        elevation = math.degrees(math.asin(max(-1, min(1, sin_elevation))))
        return max(0.0, elevation)  # Can't be negative (below horizon)

    def predict_solar(self, hour: float, day_of_year: int,
                      cloud_cover: float = 0.3) -> float:
        """
        Predict solar power output (kWh) using physics-based model.

        Steps:
        1. Calculate solar elevation angle
        2. Compute extraterrestrial irradiance (top of atmosphere)
        3. Apply atmospheric transmittance (cloud cover)
        4. Convert to panel power output

        Args:
            hour: Local solar time [0, 23]
            day_of_year: Day of year [1, 365]
            cloud_cover: Fraction of sky covered [0, 1]

        Returns:
            power_kwh: Solar power output in kWh
        """
        elevation = self.solar_elevation(hour, day_of_year)
        if elevation <= 0:
            return 0.0

        # Extraterrestrial irradiance (W/m²) — solar constant corrected for Earth's orbit
        eccentricity = 1 + 0.033 * math.cos(math.radians(360 * day_of_year / 365))
        I0 = 1361.0 * eccentricity  # W/m²

        # Direct Normal Irradiance with Linke turbidity model
        sin_elev = math.sin(math.radians(elevation))
        air_mass = 1.0 / max(sin_elev, 0.087)  # Kasten-Young formula
        transmittance = 0.7 ** (air_mass ** 0.678)  # Clear-sky transmittance

        # Cloud cover reduces irradiance
        clearness = 1.0 - 0.75 * (cloud_cover ** 3.4)

        # Global Horizontal Irradiance (W/m²)
        GHI = I0 * transmittance * clearness * sin_elev

        # Panel power (kW)
        power_kw = (GHI / 1000.0) * self.panel_area_m2 * self.panel_efficiency
        return float(power_kw)  # kWh for 1-hour step

    def predict_wind(self, hour: float, season_factor: float = 1.0) -> float:
        """
        Predict wind power using Weibull distribution model.

        Real wind speed follows Weibull distribution.
        Power = 0.5 * ρ * A * v³ * Cp (wind turbine power equation)
        """
        # Weibull shape (k) and scale (λ) parameters
        k = 2.0      # Shape: rayleigh distribution (k=2 is common for wind)
        scale = 7.0  # Scale: mean wind speed ~6.3 m/s

        # Sample wind speed from Weibull distribution
        wind_speed = scale * self._rng.weibull(k)

        # Seasonal and diurnal variation
        diurnal_factor = 1.0 + 0.2 * math.sin(2 * math.pi * (hour - 14) / 24)
        wind_speed *= diurnal_factor * season_factor

        # Wind turbine power curve
        # Cut-in: 3 m/s, Rated: 12 m/s, Cut-out: 25 m/s
        if wind_speed < 3.0:
            power_kw = 0.0
        elif wind_speed < 12.0:
            # Cubic relationship in partial load region
            power_kw = self.turbine_capacity_kw * ((wind_speed - 3) / (12 - 3)) ** 3
        elif wind_speed < 25.0:
            power_kw = self.turbine_capacity_kw  # Rated power
        else:
            power_kw = 0.0  # Cut-out for safety

        return float(power_kw)

    def predict(self, hour: float, day_of_year: int = 180,
                cloud_cover: float = 0.3) -> Tuple[float, float]:
        """
        Predict both solar and wind power.

        Returns:
            (solar_kwh, wind_kwh): Power outputs in kWh
        """
        solar = self.predict_solar(hour, day_of_year, cloud_cover)
        season_factor = 0.7 + 0.3 * math.sin(2 * math.pi * (day_of_year - 80) / 365)
        wind = self.predict_wind(hour, season_factor)
        return solar, wind

    def predict_24h_forecast(self, day_of_year: int = 180) -> Tuple[np.ndarray, np.ndarray]:
        """Generate 24-hour solar and wind forecast arrays."""
        hours = np.arange(24)
        cloud_covers = np.clip(self._rng.normal(0.3, 0.15, 24), 0, 0.9)
        solar = np.array([self.predict_solar(h, day_of_year, cloud_covers[h]) for h in hours])
        wind = np.array([self.predict_wind(h) for h in hours])
        return solar.astype(np.float32), wind.astype(np.float32)

    # ─────────────────────────────────────────────────────────────
    # OPENWEATHERMAP API (Optional)
    # ─────────────────────────────────────────────────────────────

    def predict_from_api(self) -> Optional[Tuple[float, float]]:
        """
        Fetch real weather data from OpenWeatherMap and estimate solar/wind.
        Falls back to synthetic if API call fails or no key provided.
        """
        if not self.api_key:
            print("[WeatherPredictor] No API key — using synthetic model.")
            return None

        try:
            import requests
            url = (f"https://api.openweathermap.org/data/2.5/weather"
                   f"?lat={self.latitude}&lon={self.longitude}"
                   f"&appid={self.api_key}&units=metric")
            resp = requests.get(url, timeout=5)
            data = resp.json()
            cloud_cover = data['clouds']['all'] / 100.0
            wind_speed = data['wind']['speed']  # m/s
            import datetime
            now = datetime.datetime.utcnow()
            solar = self.predict_solar(now.hour, now.timetuple().tm_yday, cloud_cover)
            # Convert API wind speed to power directly
            if wind_speed < 3.0:
                wind_power = 0.0
            elif wind_speed < 12.0:
                wind_power = self.turbine_capacity_kw * ((wind_speed - 3) / 9) ** 3
            else:
                wind_power = min(self.turbine_capacity_kw, wind_speed * 20)
            return solar, wind_power
        except Exception as e:
            print(f"[WeatherPredictor] API error: {e}. Falling back to synthetic.")
            return None
