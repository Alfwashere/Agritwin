"""Train PPO on the FarmDigitalTwin. Usage: python -m ppo.train_ppo [timesteps] [seed]"""
import sys
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from digital_twin.weather_model import load_rl_data, WeatherModel
from digital_twin.farm_environment import FarmDigitalTwin


class RewardLog(BaseCallback):
    def __init__(self):
        super().__init__(); self.rows = []
    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.rows.append((self.num_timesteps, info["episode"]["r"]))
        return True


def train(timesteps=100_000, seed=0, out="results"):
    env = Monitor(FarmDigitalTwin(WeatherModel(load_rl_data())))
    cb = RewardLog()
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=512, batch_size=64,
                learning_rate=3e-4, gamma=0.99)
    model.learn(timesteps, callback=cb)
    model.save(f"{out}/ppo_seed{seed}")
    pd.DataFrame(cb.rows, columns=["timestep", "episode_reward"]).to_csv(
        f"{out}/train_curve_seed{seed}.csv", index=False)
    return model


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000,
          int(sys.argv[2]) if len(sys.argv) > 2 else 0)
