import json
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium import spaces

from classifier import FEATURES
from classifier.predict import predict
import config
from dataset import load_dataset, load_rl_data
from digital_twin.nutrients import SOIL_FIELDS
from digital_twin.whatif import WhatIf
from integrated_predict import _check_models, integrated_predict, what_if
from ppo.irrigation import IrrigationTwin


@pytest.fixture(scope="module")
def sample():
    return load_dataset().iloc[0].to_dict()


def test_end_to_end_and_nutrient_independence(sample):
    before = sample.copy()
    settings = dict(initial_storage_mm=21, effective_rainfall_mm=2)
    result = integrated_predict(sample, **settings)
    json.dumps(result, allow_nan=False)
    assert sample == before
    stress = result["stress"]
    vote = stress["soft_vote"]
    for name in ("random_forest", "gradient_boosting", "soft_vote", "calibrated"):
        probs = stress[name]["probabilities"]
        assert sum(probs.values()) == pytest.approx(1)
        assert stress[name]["prediction"] == max(probs, key=probs.get)
    for name in ("random_forest", "gradient_boosting"):
        model = config.MODELS / "classifier" / f"{name}.joblib"
        assert stress[name]["prediction"] == predict(load_dataset().head(1), model)[0]
    for label, value in vote["probabilities"].items():
        assert value == pytest.approx(np.mean([stress[k]["probabilities"][label]
                                              for k in ("random_forest", "gradient_boosting")]))
    assert vote["confidence_pct"] == pytest.approx(100 * max(vote["probabilities"].values()))
    shap = result["shap"]
    assert shap["base"] + sum(shap["contributions"].values()) == pytest.approx(
        vote["probabilities"][shap["class_name"]])
    soil = result["nutrient_assessment"]
    for key in SOIL_FIELDS:
        assert soil["values"][key] == sample[key]
        assert soil["raw_shap_contributions"][key] == shap["contributions"][key]
        assert 0 <= soil["descriptive_percentiles"][key] <= 100
    water = result["ppo_water"]
    assert water["total_rainfall_mm"] == sample["rainfall_mm"]
    assert water["effective_rainfall_mm"] == result["ppo"]["observation"][4] == 2
    assert water["measured_moisture_pct"] == sample["soil_moisture_pct"]
    assert water["initial_simulated_moisture_pct"] == 17
    assert water["hypothetical_moisture_pct"] == pytest.approx(
        sample["soil_moisture_pct"] + water["simulated_moisture_pct"]
        - water["simulated_without_irrigation_pct"])
    changed = {**sample, **{k: sample[k] / 2 for k in SOIL_FIELDS}}
    after = integrated_predict(changed, **settings)
    assert after["nutrient_assessment"]["values"] != soil["values"]
    assert after["ppo"] == result["ppo"]
    assert after["ppo_water"] == water


def test_single_request_and_limits(sample):
    edits = {"nitrogen_mg_kg": 0}
    request = what_if(sample, edits=edits, irrigation_mm=0)
    original, scenario = request["original"], request["scenario"]
    assert scenario["hypothetical"] and not original["hypothetical"]
    assert scenario["irrigation_mm"] == 0
    assert scenario["hypothetical_moisture_pct"] == sample["soil_moisture_pct"]
    assert scenario["nutrient_assessment"]["outside_training_range"] == list(edits)
    assert original["nutrient_assessment"]["values"]["nitrogen_mg_kg"] != 0
    assert scenario["shap"]["class_name"] == original["shap"]["class_name"]
    limited = what_if(sample, irrigation_mm=15, effective_rainfall_mm=0,
                      moisture_limits=(0, sample["soil_moisture_pct"]))
    json.dumps(limited, allow_nan=False)
    row = limited["scenario"]
    assert row["moisture_warning"] and row["hypothetical_moisture_pct"] > sample["soil_moisture_pct"]
    assert row["stress"]["soft_vote"]["prediction"] is None
    assert row["shap"]["base"] is None
    auto = what_if(sample, edits=edits)
    assert auto["scenario"]["irrigation_mm"] == auto["ppo"]["irrigation_mm"]
    assert auto["scenario"]["simulated_moisture_pct"] == auto["ppo_water"]["simulated_moisture_pct"]


@pytest.mark.parametrize("changes,options", [
    ({"soil_ph": 16}, {}), ({"nitrogen_mg_kg": -1}, {}), ({"soil_moisture_pct": np.nan}, {}),
    ({"rainfall_mm": -1}, {}), ({}, {"initial_storage_mm": 61}),
    ({}, {"effective_rainfall_mm": 100}), ({}, {"effective_rainfall_mm": -1}),
    ({}, {"irrigation_mm": -1}), ({}, {"edits": {"soil_ph": -1}}),
])
def test_reject_invalid(sample, changes, options):
    with pytest.raises(ValueError):
        what_if({**sample, **changes}, **options)


def test_incompatible_spaces_and_feature_order(monkeypatch):
    twin = IrrigationTwin(load_rl_data())
    policy = SimpleNamespace(observation_space=spaces.Box(0, 100, (8,)),
                             action_space=twin.action_space)
    analysis = WhatIf()
    with pytest.raises(ValueError, match="PPO"):
        _check_models(analysis, policy, twin)
    policy.observation_space = twin.observation_space
    pipeline = analysis.model.named_estimators_["gradient_boosting"]
    monkeypatch.setattr(pipeline["impute"], "feature_names_in_", np.array(FEATURES[::-1]))
    with pytest.raises(ValueError, match="feature order"):
        _check_models(analysis, policy, twin)
