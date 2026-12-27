"""Stochastic weather generator that resamples the dataset's empirical values."""
import numpy as np
import pandas as pd


def load_rl_data(path="dataset/AgriTwin_Sample_Dataset.xlsx"):
    return pd.read_excel(path, sheet_name="DigitalTwin_RL_Data")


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
