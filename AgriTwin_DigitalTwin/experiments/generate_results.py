"""Phase 7: compare policies, save tables and figures into results/.
PPO is included automatically if models/<source>/ppo_seed*.zip exist."""
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from digital_twin.weather_model import load_rl_data, WeatherModel
from ppo.baseline import RuleBased, NoIrrigation, RandomPolicy, AlwaysMedium
from ppo.evaluate_ppo import run_policy, summarise

from config import RESULTS as OUT, MODELS


def load_ppo_policies():
    paths = sorted(glob.glob(f"{MODELS}/ppo_seed*.zip"))
    if not paths:
        return []
    from stable_baselines3 import PPO
    from ppo.evaluate_ppo import SB3Policy
    return [SB3Policy(PPO.load(p), name=f"PPO (seed {p.split('seed')[-1][:-4]})") for p in paths]


def main(n_episodes=200):
    data = load_rl_data()
    print(f"{data.attrs['source']}-data, simulation-based | SHA-256 {data.attrs['sha256']}")
    weather = WeatherModel(data)
    OUT.mkdir(parents=True, exist_ok=True)
    policies = [NoIrrigation(), AlwaysMedium(), RandomPolicy(), RuleBased()] + load_ppo_policies()
    df = pd.concat([run_policy(p, weather, n_episodes) for p in policies], ignore_index=True)
    df.to_csv(f"{OUT}/evaluation_steps.csv", index=False)
    table = summarise(df)
    table.to_csv(f"{OUT}/summary_table.csv")
    print(table.round(2).to_string())

    # Fig 1: mean storage trajectory
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, g in df.groupby("policy"):
        m = g.groupby("t").storage_next.mean(); ax.plot(m.index + 1, m.values, marker="o", label=name)
    ax.axhline(38, ls="--", c="grey", lw=1, label="Reward target (38 mm)")
    ax.set_xlabel("Time step"); ax.set_ylabel("Mean soil-water storage (mm)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_storage_over_time.png", dpi=200); plt.close(fig)

    # Fig 2: water balance for rule-based, mean per step
    g = df[df.policy == "Rule-based"].groupby("t")[["rain", "irrigation", "et", "drainage"]].mean()
    ax = g.plot(kind="bar", figsize=(7, 4)); ax.set_xlabel("Time step"); ax.set_ylabel("Mean mm per step")
    ax.set_title("Water-balance components (rule-based policy)")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_water_balance.png", dpi=200); plt.close()

    # Fig 3: irrigation + reward per policy
    ep = df.groupby(["policy", "episode"]).agg(water=("irrigation", "sum"), reward=("reward", "sum")).reset_index()
    m = ep.groupby("policy")[["water", "reward"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    m.water.plot(kind="barh", ax=axs[0], title="Mean irrigation per episode (mm)")
    m.reward.plot(kind="barh", ax=axs[1], title="Mean episode reward")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_policy_comparison.png", dpi=200); plt.close(fig)

    # Fig 4: PPO training curves, if present
    curves = sorted(glob.glob(f"{OUT}/train_curve_seed*.csv"))
    if curves:
        fig, ax = plt.subplots(figsize=(7, 4))
        for c in curves:
            d = pd.read_csv(c); ax.plot(d.timestep, d.episode_reward.rolling(50, min_periods=1).mean(),
                                        label=c.split("seed")[-1][:-4])
        ax.set_xlabel("Training timesteps"); ax.set_ylabel("Episode reward (rolling mean, 50)")
        ax.legend(title="seed"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_ppo_training.png", dpi=200)
    return table


if __name__ == "__main__":
    main()
