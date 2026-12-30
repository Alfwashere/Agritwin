import numpy as np
import pytest

from dataset import load_rl_data
from digital_twin.farm_environment import FarmDigitalTwin
from digital_twin.scenarios import SCENARIOS, compare
from digital_twin.soil_water_model import SoilWaterParams, storage_to_moisture, transition
from digital_twin.weather_model import WeatherModel
from experiments.validation import replay


def test_recorded_legacy_replay():
    rows = replay()
    assert len(rows) == 160
    assert (rows.err_storage.abs() < 0.011).all()
    assert (rows.err_drain.abs() < 0.02).all()


def test_insufficient_water_and_efficiency():
    params = SoilWaterParams(s_min=10, eta_irr=0.5)
    physical = transition(11, 1, 4, 8, params)
    assert physical.storage_next == 10
    assert physical.actual_et == 4
    assert physical.overflow == physical.drainage == physical.residual == 0
    legacy = transition(11, 1, 4, 8, params, "legacy")
    assert legacy.actual_et == 8
    assert legacy.residual == -4
    assert transition(10, 0, 0, 3, params).actual_et == 0


@pytest.mark.parametrize("fraction", [0, 0.35, 1])
def test_overflow(fraction):
    params = SoilWaterParams(drain_frac=fraction)
    step = transition(59, 12, 5, 6, params)
    assert step.storage_next == params.s_max
    assert step.drainage == pytest.approx(10 * fraction)
    assert step.overflow == pytest.approx(10 * (1 - fraction))
    assert step.residual == pytest.approx(0)
    legacy = transition(59, 12, 5, 6, params, "legacy")
    assert legacy.residual == pytest.approx(step.overflow)


def test_manual_reset_and_moisture():
    params = SoilWaterParams(s_min=5, root_depth_mm=200, moisture_at_min_pct=12)
    assert storage_to_moisture(5, params) == 12
    weather = WeatherModel(load_rl_data())
    env = FarmDigitalTwin(weather, params, horizon=1, mode="physical")
    initial = dict(s0=25, temperature_c=30, humidity_pct=80, rain_mm=2)
    obs, _ = env.reset(seed=12, options=initial)
    np.testing.assert_allclose(obs, [25, 22, 30, 80, 2])
    obs, _, done, truncated, info = env.step(1)
    assert done and not truncated
    assert env.observation_space.contains(obs)
    assert info["storage_next"] == pytest.approx(25 + 2 + 5 - info["actual_et"])
    with pytest.raises(RuntimeError):
        env.step(0)
    legacy = FarmDigitalTwin(weather)
    assert legacy.reset(seed=12, options=initial)[0][1] == pytest.approx(100 * 25 / 60)
    with pytest.raises(ValueError):
        env.reset(options={"s0": 61})
    with pytest.raises(ValueError):
        env.reset(options={"rain_mm": -1})


@pytest.mark.parametrize("settings", [
    {"eta_irr": 1.1}, {"drain_frac": -1}, {"root_depth_mm": 0}, {"s_min": 60},
])
def test_invalid_parameters(settings):
    with pytest.raises(ValueError):
        SoilWaterParams(**settings)


def test_seeded_scenarios():
    data = load_rl_data()
    rows = compare(data, seed=42)
    assert rows.equals(compare(data, seed=42))
    assert len(rows) == len(SCENARIOS) * 30 * 2
    physical = rows[rows["mode"] == "physical"]
    legacy = rows[rows["mode"] == "legacy"]
    for key in ["rain", "temp", "humidity", "irrigation"]:
        np.testing.assert_array_equal(physical[key], legacy[key])
    assert physical.storage_next.between(0, 60).all()
    assert (physical.actual_et <= physical.potential_et).all()
    np.testing.assert_allclose(
        physical.storage_start + physical.rain + physical.effective_irrigation
        - physical.actual_et - physical.drainage - physical.overflow,
        physical.storage_next, atol=1e-10, rtol=0)
    assert physical.residual.abs().max() < 1e-10
    assert physical.loc[physical.scenario == "drought", "rain"].sum() == 0
    assert physical.loc[physical.scenario == "no_irrigation", "irrigation"].sum() == 0
    assert set(physical.irrigation) == {0, 5, 10, 15}
