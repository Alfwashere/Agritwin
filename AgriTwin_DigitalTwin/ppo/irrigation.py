"""Phase 6 physical irrigation environment. See docs/PPO_PHASE6.md."""
import gymnasium as gym

from digital_twin.farm_environment import FarmDigitalTwin
from digital_twin.weather_model import ScenarioWeather, WeatherModel

LOW, HIGH = 30.0, 46.0
HORIZON = 30
TRAIN_RAIN = (0.0, 0.15, 0.5, 1.0, 1.5)
# name -> (rain multiplier, warming in degrees C)
EVALUATION = {"hot_drought": (0, 5), "dry": (0.1, 0), "reduced": (0.35, 0),
              "sample": (1, 0), "wet": (2, 0)}


def reward_terms(info):
    storage = info["storage_next"]
    return dict(deficiency_cost=-max(LOW - storage, 0) / 8,
                excess_cost=-max(storage - HIGH, 0) / 8,
                irrigation_cost=-info["irrigation"] / 60,
                drainage_cost=-info["drainage"] / 60,
                overflow_cost=-info["overflow"] / 60)


class IrrigationTwin(FarmDigitalTwin):
    def __init__(self, data):
        self.pool = WeatherModel(data)
        super().__init__(self.pool, mode="physical", horizon=HORIZON, s0_range=(0, 60))

    def reset(self, seed=None, options=None):
        # Seed before sampling the episode regime. The parent then continues
        # this generator for starting storage and weather, independent of actions.
        gym.Env.reset(self, seed=seed)
        self.scenario = (options or {}).get("scenario")
        if self.scenario is None:
            rain, warming = self.np_random.choice(TRAIN_RAIN), 0
            self.scenario = f"train_{rain:g}"
        else:
            rain, warming = EVALUATION[self.scenario]
        self.weather = ScenarioWeather(self.pool, rain_factor=rain, warming_c=warming)
        return super().reset(options=options)

    def step(self, action):
        obs, _, done, truncated, info = super().step(action)
        terms = reward_terms(info)
        info.update(terms, scenario=self.scenario)
        return obs, sum(terms.values()), done, truncated, info
