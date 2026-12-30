"""Paired physical simulations with repeated manual weather and constant soil chemistry."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from digital_twin.farm_environment import FarmDigitalTwin
from digital_twin.soil_water_model import ACTION_MM, storage_to_moisture
from ppo.baseline import NoIrrigation, RuleBased
from ppo.irrigation import reward_terms


@dataclass
class FixedWeather:
    temperature: float
    humidity: float
    rain: float

    def sample(self, rng):
        return self.temperature, self.humidity, self.rain


def defaults(row):
    water = row["analysis"]["ppo_water"]
    return dict(temperature=row["temperature_c"], humidity=row["relative_humidity_pct"],
                rain=water["effective_rainfall_mm"], storage=water["initial_storage_mm"],
                amount=water["irrigation_mm"])


def simulate(row, *, temperature, humidity, rain, storage, amount, steps):
    weather = FixedWeather(temperature, humidity, rain)
    twin = FarmDigitalTwin(weather, horizon=steps, mode="physical")
    twin.reset(seed=0, options={"s0": storage, "observation": row})
    records = []
    for step in range(1, steps + 1):
        _, _, _, _, info = twin.step(ACTION_MM.index(amount))
        records.append(dict(step=step, **info, **asdict(twin.nutrients),
                            moisture_pct=storage_to_moisture(info["storage_next"], twin.p),
                            reward=sum(reward_terms(info).values())))
    return pd.DataFrame(records)


def policies(row):
    """Replay the saved deterministic PPO action and evaluate both alternatives once."""
    result = row["analysis"]
    obs = np.asarray(result["ppo"]["observation"], dtype=np.float32)
    choices = {"PPO": result["ppo"]["action"], RuleBased.name: RuleBased().predict(obs),
               NoIrrigation.name: NoIrrigation().predict(obs)}
    records = []
    for name, action in choices.items():
        inputs = defaults(row)
        inputs["amount"] = ACTION_MM[action]
        step = simulate(row, **inputs, steps=1).iloc[0]
        if name == "PPO":
            for field, saved in (("storage_next", "next_storage_mm"), ("reward", "reward"),
                                 ("irrigation", "irrigation_mm")):
                if not np.isclose(step[field], result["ppo_water"][saved]):
                    raise ValueError("Saved PPO step differs from this twin. Analyse the entry again.")
        records.append({"Policy": name, "Action": action, "Water (mm)": step.irrigation,
                        "Next storage (mm)": step.storage_next, "Drainage (mm)": step.drainage,
                        "Overflow (mm)": step.overflow, "Reward": step.reward})
    return pd.DataFrame(records)
