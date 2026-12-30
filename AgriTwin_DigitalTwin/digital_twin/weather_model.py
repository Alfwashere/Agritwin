"""Stochastic weather generator that resamples the dataset's empirical values."""
import numpy as np
import pandas as pd
from dataset import load_rl_data


class WeatherModel:
    """Samples (temperature, humidity) pairs and rainfall independently,
    with replacement, from the recorded data. It is an empirical bootstrap,
    not a validated climate model."""

    def __init__(self, df: pd.DataFrame):
        self.th = df[["temperature_c", "relative_humidity_pct"]].to_numpy()
        self.rain = df["effective_rainfall_mm"].to_numpy()

    def sample(self, rng: np.random.Generator):
        t, h = self.th[rng.integers(len(self.th))]
        r = float(self.rain[rng.integers(len(self.rain))])
        return float(t), float(h), r


class ScenarioWeather:
    """Illustrative transformations of the same seeded sample sequence."""

    def __init__(self, weather, rain_factor=1.0, extra_rain_mm=0.0, warming_c=0.0):
        self.weather = weather
        self.rain_factor = rain_factor
        self.extra_rain_mm = extra_rain_mm
        self.warming_c = warming_c

    def sample(self, rng):
        temp, humidity, rain = self.weather.sample(rng)
        return (min(60.0, temp + self.warming_c), humidity,
                self.rain_factor * rain + self.extra_rain_mm)
