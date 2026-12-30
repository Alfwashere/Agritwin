"""Short paired probes of the original reward, using training weather only."""
from dataclasses import replace
from itertools import product

import pandas as pd

from dataset import load_rl_data
from digital_twin.farm_environment import FarmDigitalTwin
from digital_twin.soil_water_model import SoilWaterParams
from digital_twin.weather_model import ScenarioWeather, WeatherModel


def split_weather(data):
    ids = sorted(data.episode_id.unique())
    if len(ids) < 2:
        raise ValueError("Need separate weather episodes for training and evaluation")
    held = data.episode_id.isin(ids[-max(1, len(ids) // 5):])
    return data.loc[~held], data.loc[held]


def diagnose(data):
    base = WeatherModel(split_weather(data)[0])
    rows = []
    for factor, start, horizon, cost in product((1, 0), (15, 38, 55), (1, 8, 30), (0.08, 0)):
        env = FarmDigitalTwin(ScenarioWeather(base, rain_factor=factor),
                              replace(SoilWaterParams(), water_penalty=cost), horizon)
        for seed in range(12):
            returns = []
            for first in (0, 1):
                env.reset(seed=seed, options={"s0": start})
                total = rain = demand = 0
                for step in range(horizon):
                    _, reward, _, _, info = env.step(first if step == 0 else 0)
                    total += reward
                    rain += info["rain"]
                    demand += info["potential_et"]
                returns.append(total)
            rows.append((factor, start, horizon, cost, rain/horizon, demand/horizon,
                         returns[1] - returns[0]))
    frame = pd.DataFrame(rows, columns=["rain_factor", "start", "steps", "cost",
                                       "rain_mm_step", "et_mm_step", "gain_5mm"])
    return frame.groupby(["rain_factor", "start", "steps", "cost"]).mean()


if __name__ == "__main__":
    data = load_rl_data()
    print(f"{data.attrs['source']}-data, simulation-based | legacy paired probes")
    print(diagnose(data).round(4).to_string())
