import numpy as np
import pytest

from dataset import load_rl_data
from digital_twin.soil_water_model import ACTION_MM
from ppo.baseline import AlwaysMedium, NoIrrigation
from ppo.diagnose import split_weather
from ppo.evaluate_ppo import run_policy
from ppo.irrigation import EVALUATION, HORIZON, IrrigationTwin, reward_terms
from ppo.report import episode_metrics


@pytest.mark.parametrize("storage,expected", [(22, -1), (30, 0), (46, 0), (54, -1)])
def test_costs(storage, expected):
    terms = reward_terms(dict(storage_next=storage, irrigation=10, drainage=3, overflow=7))
    assert sum(terms.values()) == pytest.approx(expected - 20 / 60)


def test_irrigation_interface_and_reward():
    train, held = split_weather(load_rl_data())
    assert set(train.episode_id).isdisjoint(held.episode_id)
    env = IrrigationTwin(train)
    obs, _ = env.reset(seed=11)
    assert env.observation_space.contains(obs) and obs.shape == (5,)
    assert env.action_space.n == 4 and ACTION_MM == [0, 5, 10, 15]
    for action in range(4):
        _, reward, _, _, info = env.step(action)
        assert info["scenario"].startswith("train_")
        assert info["irrigation"] == ACTION_MM[action]
        assert reward == pytest.approx(sum(reward_terms(info).values()))


def test_paired_weather_and_accounting():
    _, held = split_weather(load_rl_data())
    env = IrrigationTwin(held)
    def run(policy):
        return run_policy(policy, None, len(EVALUATION), env=env, scenarios=list(EVALUATION))

    dry, medium = run(NoIrrigation()), run(AlwaysMedium())
    assert set(dry.scenario) == set(EVALUATION)
    assert dry[["rain", "temp", "humidity"]].equals(medium[["rain", "temp", "humidity"]])
    assert dry.storage_start[dry.t == 0].equals(medium.storage_start[medium.t == 0])
    ep = episode_metrics(medium)
    assert ep.irrigation.eq(10 * HORIZON).all()
    assert ep.action_10mm_fraction.eq(1).all()
    np.testing.assert_allclose(ep.inside_fraction + ep.below_fraction + ep.above_fraction, 1)
    np.testing.assert_allclose(ep.overflow, medium.groupby("scenario").overflow.sum())
