"""FarmDigitalTwin: Gymnasium environment wrapping the soil-water model."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

if __package__:
    from .nutrients import NutrientState
    from .soil_water_model import (SoilWaterParams, ACTION_MM, evapotranspiration,
                                   transition, storage_to_moisture, reward as reward_fn)
    from .weather_model import WeatherModel
else:  # Running this file directly in an editor or terminal.
    from nutrients import NutrientState
    from soil_water_model import (SoilWaterParams, ACTION_MM, evapotranspiration,
                                  transition, storage_to_moisture, reward as reward_fn)
    from weather_model import WeatherModel


class FarmDigitalTwin(gym.Env):
    """Observation (5): storage mm, moisture %, temperature C, humidity %, rainfall mm
    (the weather of the CURRENT step, known before choosing irrigation, as in the dataset).
    Actions: 0 none, 1 low (5 mm), 2 medium (10 mm), 3 high (15 mm).
    Episode: `horizon` steps (dataset: 8).

    Legacy retains normalized storage. Physical uses assumed volumetric moisture."""
    metadata = {"render_modes": []}

    def __init__(self, weather: WeatherModel, params: SoilWaterParams = SoilWaterParams(),
                 horizon: int = 8, s0_range=None, mode="legacy"):
        if mode not in ("legacy", "physical"):
            raise ValueError("Mode must be legacy or physical")
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("Horizon must be a positive integer")
        if s0_range is None:
            s0_range = ((15.0, 55.0) if params.s_min <= 15 and params.s_max >= 55
                        else (params.s_min, params.s_max))
        if not params.s_min <= s0_range[0] <= s0_range[1] <= params.s_max:
            raise ValueError("Initial storage range outside bounds")
        self.mode = mode
        if mode == "physical":
            storage_to_moisture(params.s_max, params)
        super().__init__()
        self.weather, self.p, self.horizon, self.s0_range = weather, params, horizon, s0_range
        self.action_space = spaces.Discrete(len(ACTION_MM))
        self.observation_space = spaces.Box(
            low=np.array([0, 0, -90 if mode == "physical" else 0, 0, 0], dtype=np.float32),
            high=np.array([params.s_max, 100, 60, 100, np.inf if mode == "physical" else 100], dtype=np.float32))
        self.s = self.t = None
        self._w = None
        self._nutrients = None

    @property
    def nutrients(self):
        """Optional manual state outside the five PPO observations."""
        return self._nutrients

    def edit_nutrients(self, **changes):
        if self.nutrients is None:
            raise ValueError("Reset with a manual observation before editing nutrients")
        self._nutrients = self.nutrients.edited(**changes)

    def get_observation(self):
        T, H, R = self._w
        moisture = (storage_to_moisture(self.s, self.p) if self.mode == "physical"
                    else 100 * self.s / self.p.s_max)
        return np.array([self.s, moisture, T, H, R], dtype=np.float32)

    def reset(self, seed=None, options=None):
        """Pass options['observation'] to initialise N, P, K and pH for this episode."""
        super().reset(seed=seed)
        rng = self.np_random
        self.s = float(rng.uniform(*self.s0_range))
        if options and "s0" in options:
            self.s = float(options["s0"])
        if not self.p.s_min <= self.s <= self.p.s_max:
            raise ValueError("Initial storage outside bounds")
        self.t = 0
        options = options or {}
        self._nutrients = (NutrientState.from_observation(options["observation"])
                           if "observation" in options else None)
        sampled = self.weather.sample(rng)
        self._w = tuple(float(options.get(key, value)) for key, value in
                        zip(("temperature_c", "humidity_pct", "rain_mm"), sampled))
        temp, humidity, rain = self._w
        if not (np.isfinite(self._w).all() and -90 <= temp <= 60
                and 0 <= humidity <= 100 and rain >= 0):
            raise ValueError("Invalid initial weather")
        return self.get_observation(), {}

    def calculate_reward(self, s_next, irrigation):
        return reward_fn(s_next, irrigation, self.p)

    def step(self, action):
        T, H, R = self._w
        if self.t >= self.horizon:
            raise RuntimeError("Reset before starting another episode")
        if not self.action_space.contains(action):
            raise ValueError("Unknown irrigation action")
        irr = ACTION_MM[int(action)]
        et = evapotranspiration(T, H, self.p)
        balance = transition(self.s, R, irr, et, self.p, self.mode)
        s_next = balance.storage_next
        rew = self.calculate_reward(s_next, irr)
        info = dict(storage_start=self.s, rain=R, irrigation=irr, et=balance.actual_et,
                    potential_et=et, actual_et=balance.actual_et, mode=self.mode,
                    effective_irrigation=self.p.eta_irr * irr, overflow=balance.overflow,
                    residual=balance.residual, drainage=balance.drainage, storage_next=s_next, temp=T, humidity=H)
        self.s = s_next
        self.t += 1
        terminated = self.t >= self.horizon
        if not terminated:
            self._w = self.weather.sample(self.np_random)
        return self.get_observation(), float(rew), terminated, False, info
