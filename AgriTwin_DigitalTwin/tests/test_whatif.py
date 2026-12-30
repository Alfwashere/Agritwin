import numpy as np
import pandas as pd
import pytest

import config
from classifier import FEATURES, features
from dataset import load_rl_data
from digital_twin import whatif
from digital_twin.farm_environment import FarmDigitalTwin
from digital_twin.nutrients import NPK, SOIL_FIELDS, NutrientState
from digital_twin.soil_water_model import SoilWaterParams, storage_to_moisture
from digital_twin.weather_model import WeatherModel


@pytest.fixture(scope="module")
def analysis():
    return whatif.WhatIf()


@pytest.fixture
def observation(analysis):
    return analysis.training.iloc[0].to_dict()


def test_virtual_soil_is_independent_of_water_and_ppo(observation):
    env = FarmDigitalTwin(WeatherModel(load_rl_data()), mode="physical", horizon=3)
    initial, _ = env.reset(seed=42, options={"observation": observation})
    original = NutrientState.from_observation(observation)
    assert initial.shape == (5,) and env.action_space.n == 4
    assert env.nutrients == original
    for action in (0, 3):
        env.step(action)
        assert env.nutrients == original
    env.edit_nutrients(nitrogen_mg_kg=0)
    env.step(2)
    assert env.nutrients == original.edited(nitrogen_mg_kg=0)
    assert observation["nitrogen_mg_kg"] == original.nitrogen_mg_kg
    env.reset()
    assert env.nutrients is None


def test_independent_edits_and_saved_model(analysis, observation):
    original = observation.copy()
    edits = {"phosphorus_mg_kg": observation["phosphorus_mg_kg"] / 2}
    rows = analysis.compare(observation, edits=edits)
    assert observation == original
    assert len(rows) == 13 and rows.scope.eq("sample-data, simulation-based").all()
    assert rows.rainfall_mm.eq(original["rainfall_mm"]).all()
    for field in NPK:
        name = field.removesuffix("_mg_kg")
        assert rows.at[name + "_down", field] < original[field] < rows.at[name + "_up", field]
        assert rows.at["combined_npk", field] == rows.at[name + "_up", field]
        assert rows.at["elevated_concentrations", field] == analysis.reference[field].max()
        for other in set(SOIL_FIELDS) - {field}:
            assert rows.at[name + "_down", other] == rows.at[name + "_up", other] == original[other]
    assert rows.at["ph_change", "soil_ph"] != original["soil_ph"]
    for field in SOIL_FIELDS:
        assert rows.at["nutrient_only", field] == edits.get(field, original[field])
        assert rows.at["irrigation_plus_nutrients", field] == rows.at["nutrient_only", field]
        assert rows.at["irrigation_only", field] == original[field]

    x = features(rows.assign(soil_moisture_pct=rows.hypothetical_moisture_pct))
    assert x.loc["original"].to_dict() == {k: original[k] for k in FEATURES}
    np.testing.assert_array_equal(rows.prediction, analysis.model.predict(x))
    probabilities = analysis.model.predict_proba(x)
    for i, label in enumerate(analysis.model.classes_):
        np.testing.assert_allclose(rows[f"probability_{label}"], probabilities[:, i])
        np.testing.assert_allclose(rows[f"delta_{label}_pp"],
                                   100 * (probabilities[:, i] - probabilities[0, i]))


def test_paired_physical_step_and_separate_moisture(analysis, observation, monkeypatch):
    params = SoilWaterParams(eta_irr=0.5, root_depth_mm=250)
    calls = []
    steps = []
    transition = whatif.transition

    def track(s, rain, irrigation, et, p, mode):
        calls.append((s, rain, irrigation, et, p, mode))
        step = transition(s, rain, irrigation, et, p, mode)
        steps.append(step)
        return step

    monkeypatch.setattr(whatif, "transition", track)
    rows = analysis.compare(observation, params=params, s0=30, irrigation_mm=15)
    assert len(calls) == 2
    assert calls == [(30, observation["rainfall_mm"], amount, calls[0][3], params, "physical")
                     for amount in (0, 15)]
    control, irrigated = [storage_to_moisture(step.storage_next, params) for step in steps]
    assert control < irrigated < control + 100 * 15 / params.root_depth_mm
    measured = observation["soil_moisture_pct"]
    assert rows.measured_moisture_pct.eq(measured).all()
    assert rows.simulated_without_irrigation_pct.eq(control).all()
    for _, row in rows.iterrows():
        simulated = irrigated if row.irrigation_mm else control
        assert row.simulated_moisture_pct == simulated
        assert row.hypothetical_moisture_pct == measured + (simulated - control)


@pytest.mark.parametrize("measured, limits", [(100, (0, 100)), (50, (0, 51))])
def test_invalid_estimate_retained_and_unscored(analysis, observation, measured, limits):
    observation.update(soil_moisture_pct=measured, rainfall_mm=0)
    rows = analysis.compare(observation, moisture_limits=limits)
    invalid = rows.loc[["irrigation_only", "irrigation_plus_nutrients"]]
    assert invalid.hypothetical_moisture_pct.gt(limits[1]).all()
    assert invalid.moisture_out_of_bounds.all()
    assert invalid.prediction.isna().all() and invalid.probability_Low.isna().all()
    assert invalid.calibrated_probability_Low.isna().all()
    assert invalid.shap_soil_ph.isna().all()
    assert pd.notna(rows.at["original", "prediction"])


def test_training_flags_do_not_reject_possible_values(analysis, observation):
    observation.update(temperature_c=analysis.maximum.temperature_c + 1, rainfall_mm=0)
    edits = {name: analysis.maximum[name] + 1 for name in SOIL_FIELDS}
    rows = analysis.compare(observation, edits=edits)
    assert set(rows.at["original", "outside_training_range"].split(", ")) == {
        "temperature_c", "rainfall_mm"}
    assert set(rows.at["nutrient_only", "outside_training_range"].split(", ")) == {
        "temperature_c", "rainfall_mm", *SOIL_FIELDS}
    assert rows.prediction.notna().all()
    assert rows.at["elevated_concentrations", "outside_training_range"] == rows.at[
        "original", "outside_training_range"]


def test_moisture_extrapolation_and_saturation(analysis, observation):
    observation.update(soil_moisture_pct=analysis.maximum.soil_moisture_pct)
    rows = analysis.compare(observation)
    assert rows.at["original", "outside_training_range"] == ""
    assert rows.at["irrigation_only", "outside_training_range"] == "soil_moisture_pct"
    assert pd.notna(rows.at["irrigation_only", "prediction"])
    saturated = analysis.compare(observation, s0=SoilWaterParams().s_max)
    assert saturated.hypothetical_moisture_pct.eq(observation["soil_moisture_pct"]).all()


def test_all_below_configured_minimum(analysis, observation, monkeypatch):
    def unexpected_score(x):
        pytest.fail("No invalid estimate may reach the ensemble")

    monkeypatch.setattr(analysis.model, "predict_proba", unexpected_score)
    rows = analysis.compare(observation, moisture_limits=(90, 100))
    assert rows.moisture_out_of_bounds.all() and rows.prediction.isna().all()
    assert rows.delta_High_pp.isna().all()


def test_command_for_one_record(capsys):
    whatif.main(["--record-id", "AGT-0138", "--nitrogen-mg-kg", "0",
                 "--moisture-limits", "0", "30"])
    output = capsys.readouterr().out
    assert "sample-data, simulation-based | AGT-0138" in output
    assert "irrigation_only | moisture out of bounds" in output
    assert "nutrient_only | outside training range | nitrogen_mg_kg" in output
    assert "unvalidated estimate" in output
    assert "Calibrated probabilities" in output and "SHAP for raw RF-GB" in output
    assert "qualified agricultural adviser" in output


def test_probabilities_and_fixed_class_shap(analysis):
    observation = analysis.training.set_index("record_id").loc["AGT-0138"]
    rows = analysis.compare(observation)
    assert rows.prediction.nunique() > 1
    for prefix in ("", "calibrated_"):
        probs = rows[[f"{prefix}probability_{c}" for c in analysis.model.classes_]]
        assert probs.ge(0).all().all() and probs.le(1).all().all()
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        changes = rows[[f"{prefix}delta_{c}_pp" for c in analysis.model.classes_]]
        np.testing.assert_allclose(changes, 100 * (probs - probs.loc["original"]))

    label = rows.at["original", "prediction"]
    assert rows.shap_class.eq(label).all()
    contributions = rows[[f"shap_{field}" for field in FEATURES]]
    assert contributions.notna().all().all()
    np.testing.assert_allclose(rows.shap_base + contributions.sum(axis=1),
                               rows[f"probability_{label}"], rtol=0, atol=1e-8)


def test_descriptive_percentiles_and_optional_ranges(analysis, observation, monkeypatch):
    monkeypatch.setattr(config, "SOIL_REFERENCE_RANGES", {})
    rows = analysis.compare(observation)
    assert rows.reference_warning.eq("").all()
    for field in SOIL_FIELDS:
        expected = 100 * analysis.reference[field].le(observation[field]).mean()
        assert rows.at["original", f"percentile_{field}"] == pytest.approx(expected)
    assert rows.at["elevated_concentrations", "percentile_nitrogen_mg_kg"] == 100
    n = observation["nitrogen_mg_kg"]
    monkeypatch.setattr(config, "SOIL_REFERENCE_RANGES", {"nitrogen_mg_kg": (n, n)})
    checked = rows.assign(soil_moisture_pct=rows.hypothetical_moisture_pct)
    analysis._describe(checked)
    assert checked.at["original", "reference_warning"] == ""
    assert "above" in checked.at["nitrogen_up", "reference_warning"]
    assert "below" in checked.at["nitrogen_down", "reference_warning"]


@pytest.mark.parametrize("changes", [
    {"soil_ph": 15}, {"nitrogen_mg_kg": -1}, {"phosphorus_mg_kg": float("inf")},
    {"soil_moisture_pct": 101}, {"relative_humidity_pct": -1}, {"rainfall_mm": -1},
    {"potassium_mg_kg": None}, {"temperature_c": True},
])
def test_invalid_manual_observation(analysis, observation, changes):
    with pytest.raises(ValueError):
        analysis.compare({**observation, **changes})


@pytest.mark.parametrize("options", [
    {"edits": {"soil_ph": -1}}, {"edits": {"potassium_mg_kg": 1_000_001}},
    {"edits": {"rainfall_mm": 1}}, {"edits": {"nitrogen_mg_kg": float("nan")}},
    {"irrigation_mm": -1}, {"s0": 61}, {"moisture_limits": (0, 101)},
    {"moisture_limits": (-1, 100)}, {"moisture_limits": (60, 50)},
    {"params": SoilWaterParams(root_depth_mm=50)},
])
def test_invalid_options(analysis, observation, options):
    with pytest.raises(ValueError):
        analysis.compare(observation, **options)
