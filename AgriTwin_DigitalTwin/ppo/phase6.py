"""Train and evaluate irrigation-only PPO on the physical twin."""
import argparse
from datetime import datetime
import json

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

import config
from dataset import load_rl_data
from .diagnose import split_weather
from .evaluate_ppo import SB3Policy
from .irrigation import EVALUATION, HORIZON, TRAIN_RAIN, IrrigationTwin
from .report import EVAL_SEED, evaluate
from .train_ppo import RewardLog


def train_seed(data, seed, steps, rollout, interval, models, results, scope):
    name = f"ppo_seed{seed}"
    log = RewardLog()
    checkpoint = CheckpointCallback(save_freq=interval, save_path=str(models / "checkpoints"),
                                    name_prefix=name)
    env = Monitor(IrrigationTwin(data))
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=rollout,
                batch_size=64, learning_rate=3e-4, gamma=0.99)
    model.learn(total_timesteps=steps, callback=[log, checkpoint])
    model.save(models / name)
    env.close()
    curve = pd.DataFrame(log.rows, columns=["timestep", "episode_reward"])
    curve.assign(scope=scope, seed=seed).to_csv(results / f"{name}_rewards.csv", index=False)
    print(f"{scope} | seed {seed} finished {model.num_timesteps} steps", flush=True)
    return SB3Policy(PPO.load(models / name, device="cpu"), name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=100_000, help="Minimum per training seed")
    parser.add_argument("--episodes", type=int, default=200, help="Evaluation episodes per policy")
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    parser.add_argument("--smoke", action="store_true", help="Fixed short pipeline check only")
    args = parser.parse_args(argv)
    if args.smoke:
        seeds, steps, episodes, rollout, interval = [0, 1], 64, 5, 64, 32
        kind = "smoke"
    else:
        seeds, steps, episodes = list(range(5)), args.timesteps, args.episodes
        rollout, interval = 512, args.checkpoint_every
        if steps < 1 or episodes < 200 or interval < 1:
            parser.error("Require positive timesteps and checkpoint interval and at least 200 episodes")
        kind = "full"
    torch.set_num_threads(1)
    data = load_rl_data()
    train, held = split_weather(data)
    scope = f"{data.attrs['source']}-data, simulation-based | Phase 6 {kind}"
    run = f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    results = config.RESULTS / "phase6" / run
    models = config.MODELS / "phase6" / run
    for folder in (results, models):
        folder.mkdir(parents=True)
        print(folder, flush=True)
    settings = dict(scope=scope, dataset_sha256=data.attrs["sha256"], seeds=seeds,
                    timesteps_requested=steps, timesteps_actual=((steps+rollout-1)//rollout)*rollout,
                    rollout=rollout, checkpoint_interval=interval, horizon=HORIZON,
                    evaluation_episodes=episodes, evaluation_seed=EVAL_SEED,
                    train_ids=train.episode_id.unique().tolist(), eval_ids=held.episode_id.unique().tolist(),
                    train_rain=TRAIN_RAIN, evaluation=EVALUATION)
    (results / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    policies = [train_seed(train, seed, steps, rollout, interval, models, results, scope)
                for seed in seeds]
    evaluate(policies, held, episodes, results, scope)
