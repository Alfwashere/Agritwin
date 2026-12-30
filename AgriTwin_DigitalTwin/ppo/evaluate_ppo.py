"""Policy evaluation on the twin. Works with any object exposing predict(obs)->action."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from digital_twin.farm_environment import FarmDigitalTwin


class SB3Policy:
    def __init__(self, model, name="PPO"):
        self.m, self.name = model, name
    def predict(self, obs):
        return int(self.m.predict(obs, deterministic=True)[0])


def run_policy(policy, weather, n_episodes=200, seed=1000, params=None, *,
               env=None, scenarios=None):
    """Same seeds => same initial storage and weather for every policy (paired comparison)."""
    kw = {} if params is None else {"params": params}
    if env is None:
        env = FarmDigitalTwin(weather, **kw)
    rows = []
    for ep in range(n_episodes):
        options = {"scenario": scenarios[ep % len(scenarios)]} if scenarios else None
        obs, _ = env.reset(seed=seed + ep, options=options)
        done, t = False, 0
        while not done:
            a = policy.predict(obs)
            obs, r, done, _, info = env.step(a)
            rows.append(dict(policy=policy.name, episode=ep, t=t, action=a, reward=r, **info))
            t += 1
    return pd.DataFrame(rows)


def summarise(df, lo=30.0, hi=46.0):
    """Per-episode metrics, then mean/std across episodes. lo/hi = ASSUMED acceptable band (mm)."""
    d = df.assign(out=((df.storage_next < lo) | (df.storage_next > hi)).astype(float))
    ep = d.groupby(["policy", "episode"]).agg(
        reward=("reward", "sum"), water_mm=("irrigation", "sum"),
        drainage_mm=("drainage", "sum"), frac_out_of_band=("out", "mean"),
        final_storage=("storage_next", "last")).reset_index()
    return ep.drop(columns="episode").groupby("policy").agg(["mean", "std"])
