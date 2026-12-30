"""Paired evaluation with separate episode and training-seed statistics."""
import pandas as pd

from .baseline import AlwaysMedium, NoIrrigation, RandomPolicy, RuleBased
from .evaluate_ppo import run_policy
from .irrigation import EVALUATION, HIGH, LOW, IrrigationTwin
from digital_twin.soil_water_model import ACTION_MM

EVAL_SEED = 1_000_000


def episode_metrics(steps):
    s = steps.storage_next
    d = steps.assign(below=s < LOW, above=s > HIGH, inside=s.between(LOW, HIGH))
    totals = ["reward", "irrigation", "drainage", "overflow", "rain", "potential_et"]
    means = ["below", "inside", "above"]
    for mm in ACTION_MM:
        key = f"action_{mm:g}mm"
        d[key] = d.irrigation.eq(mm)
        means.append(key)
    groups = d.groupby(["policy", "scenario", "episode"])
    metrics = groups[totals].sum().join(groups[means].mean().add_suffix("_fraction"))
    metrics["final_storage"] = groups.storage_next.last()
    return metrics.reset_index()


def paired_steps(policies, data, episodes):
    baselines = [NoIrrigation(), AlwaysMedium(), RandomPolicy(seed=9000), RuleBased()]
    frames = []
    for policy in baselines + policies:
        steps = run_policy(policy, None, episodes, EVAL_SEED, env=IrrigationTwin(data),
                           scenarios=list(EVALUATION))
        # Verify the pairing before aggregating any policy comparisons.
        conditions = steps[["episode", "t", "scenario", "temp", "humidity", "rain"]].copy()
        conditions["initial"] = steps.storage_start.where(steps.t == 0)
        if not frames:
            reference = conditions
        else:
            pd.testing.assert_frame_equal(reference, conditions)
        frames.append(steps)
    return pd.concat(frames, ignore_index=True)


def evaluate(policies, data, episodes, folder, scope):
    def save(frame, name):
        frame.assign(scope=scope).to_csv(folder / f"{name}.csv", index=False)

    steps = paired_steps(policies, data, episodes)
    save(steps, "steps")
    ep = episode_metrics(steps)
    save(ep, "episodes")
    measures = ep.columns[3:].tolist()
    combined = pd.concat([ep, ep.assign(scenario="all")])
    groups = combined.groupby(["policy", "scenario"])[measures]
    means = groups.mean().reset_index()
    save(means, "policy_means")
    save(groups.std().reset_index(), "episode_sd")
    ppo = means[means.policy.isin([p.name for p in policies])]
    seeds = ppo.groupby("scenario")[measures]
    save(seeds.mean().reset_index(), "seed_means")
    if len(policies) > 1:
        save(seeds.std().reset_index(), "seed_sd")
    print(scope)
    print(means.loc[means.scenario == "all"].round(4).to_string(index=False))
