"""FarmDigitalTwin: Gymnasium environment wrapping the soil-water model."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

if __package__:
    from .soil_water_model import (SoilWaterParams, ACTION_MM, evapotranspiration,
                                   water_balance, reward as reward_fn)
    from .weather_model import WeatherModel
else:  # Running this file directly in an editor or terminal.
    from soil_water_model import (SoilWaterParams, ACTION_MM, evapotranspiration,
                                  water_balance, reward as reward_fn)
    from weather_model import WeatherModel


class FarmDigitalTwin(gym.Env):
    """Observation (5): storage mm, moisture %, temperature C, humidity %, rainfall mm
    (the weather of the CURRENT step, known before choosing irrigation, as in the dataset).
    Actions: 0 none, 1 low (5 mm), 2 medium (10 mm), 3 high (15 mm).
    Episode: `horizon` steps (dataset: 8).

    Soil moisture % is a PLACEHOLDER: storage / s_max * 100. Replace with a
    documented conversion (field capacity, wilting point, root depth)."""
    metadata = {"render_modes": []}

    def __init__(self, weather: WeatherModel, params: SoilWaterParams = SoilWaterParams(),
                 horizon: int = 8, s0_range=(15.0, 55.0)):
        super().__init__()
        self.weather, self.p, self.horizon, self.s0_range = weather, params, horizon, s0_range
        self.action_space = spaces.Discrete(len(ACTION_MM))
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([params.s_max, 100, 60, 100, 100], dtype=np.float32))
        self.s = self.t = None
        self._w = None

    def get_observation(self):
        T, H, R = self._w
        return np.array([self.s, 100 * self.s / self.p.s_max, T, H, R], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.s = float(rng.uniform(*self.s0_range))
        if options and "s0" in options:
            self.s = float(options["s0"])
        self.t = 0
        self._w = self.weather.sample(rng)
        return self.get_observation(), {}

    def calculate_reward(self, s_next, irrigation):
        return reward_fn(s_next, irrigation, self.p)

    def step(self, action):
        T, H, R = self._w
        irr = ACTION_MM[int(action)]
        et = evapotranspiration(T, H, self.p)
        s_next, drain = water_balance(self.s, R, irr, et, self.p)
        rew = self.calculate_reward(s_next, irr)
        info = dict(storage_start=self.s, rain=R, irrigation=irr, et=et,
                    drainage=drain, storage_next=s_next, temp=T, humidity=H)
        self.s = s_next
        self.t += 1
        terminated = self.t >= self.horizon
        if not terminated:
            self._w = self.weather.sample(self.np_random)
        return self.get_observation(), float(rew), terminated, False, info
