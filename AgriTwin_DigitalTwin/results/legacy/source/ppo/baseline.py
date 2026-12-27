"""Rule-based irrigation baselines (act on the observation vector)."""
import numpy as np


class RuleBased:
    """Irrigate according to the storage expected after rain and ET, aiming at the 38 mm target.
    Thresholds are documented assumptions, not tuned."""
    name = "Rule-based"

    def __init__(self, low=38.0, med=32.0, high=26.0):
        self.low, self.med, self.high = low, med, high

    def predict(self, obs):
        s, _, T, H, R = obs
        expected = s + R - max(1.0, -0.0555 + 0.10024 * T - 0.025045 * H)
        if expected < self.high: return 3
        if expected < self.med:  return 2
        if expected < self.low:  return 1
        return 0


class NoIrrigation:
    name = "No irrigation"
    def predict(self, obs): return 0


class RandomPolicy:
    name = "Random"
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def predict(self, obs): return int(self.rng.integers(4))


class AlwaysMedium:
    name = "Always medium"
    def predict(self, obs): return 2
