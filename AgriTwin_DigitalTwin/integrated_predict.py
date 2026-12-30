"""Manual sample-data stress assessment and independent irrigation simulation."""
from hashlib import sha256
from math import isclose, isfinite
from numbers import Real
from pathlib import Path

import pandas as pd

import config
from classifier import FEATURES
from dataset import CLASSIFIER, LABELS, SCHEMA, load_dataset, load_rl_data
from digital_twin.nutrients import SOIL_FIELDS
from digital_twin.soil_water_model import ACTION_MM, storage_to_moisture


def sample_observation():
    """Return a workbook example for the form, without its stress label."""
    row = load_dataset(path=config.SAMPLE, source="sample").iloc[0]
    return row[["farm_id", "observation_date", "record_id", *FEATURES]].to_dict()


def _model_version(policy_path):
    """Identify the actual fitted ensemble, calibration and irrigation policy together."""
    folder = config.MODELS / "classifier"
    digest = sha256()
    for path in (folder / "soft_voting.joblib", folder / "soft_voting_calibrator.joblib", policy_path):
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _policy_path():
    folder = config.MODELS / "phase6"
    for kind in ("full", "smoke"):
        candidates = sorted(folder.glob(f"{kind}_*/ppo_seed0.zip"))
        if candidates:
            return candidates[-1]
    raise FileNotFoundError("No Phase 6 PPO policy available")


def _check_models(analysis, policy, twin):
    vote = analysis.model
    if (vote.voting != "soft" or set(vote.classes_) != set(LABELS["crop_stress_label"])
            or set(vote.named_estimators_) != {"random_forest", "gradient_boosting"}):
        raise ValueError("Expected the RF-GB soft vote and stress classes")
    for model in [vote, *vote.named_estimators_.values()]:
        if list(getattr(model, "feature_names_in_", [])) != FEATURES:
            raise ValueError("Classifier feature order mismatch")
    # VotingClassifier trains its constituent pipelines on integer codes.
    for model in vote.named_estimators_.values():
        if list(model.classes_) != list(range(len(vote.classes_))):
            raise ValueError("Unexpected encoded class order")
    if len(analysis.calibrators) != len(vote.classes_) or any(
            c.n_features_in_ != 1 or list(c.classes_) != [False, True]
            for c in analysis.calibrators):
        raise ValueError("Expected one binary calibrator per stress class")
    if (policy.observation_space != twin.observation_space
            or policy.action_space != twin.action_space):
        raise ValueError("PPO observation or action space differs from the physical twin")


def _assessment(row, classes):
    """Translate one Batch 6B row into JSON-safe fields, preserving missing scores."""
    from digital_twin.whatif import ADVICE

    values = row.to_dict()
    def number(key):
        return None if pd.isna(values[key]) else float(values[key])

    stress = {}
    for name, prefix in (("soft_vote", ""), ("calibrated", "calibrated_")):
        probs = {c: number(f"{prefix}probability_{c}") for c in classes}
        label = values[prefix + "prediction"]
        stress[name] = dict(prediction=None if pd.isna(label) else label,
                            probabilities=probs,
                            confidence_pct=None if pd.isna(label) else 100 * probs[label],
                            delta_pp={c: number(f"{prefix}delta_{c}_pp") for c in classes})
    label = values["shap_class"]
    shap = dict(output="Raw RF-GB probability", class_name=None if pd.isna(label) else label,
                base=number("shap_base"),
                contributions={k: number(f"shap_{k}") for k in FEATURES})
    outside = values["outside_training_range"].split(", ") if values["outside_training_range"] else []
    nutrients = dict(
        values={k: number(k) for k in SOIL_FIELDS},
        units={k: SCHEMA[CLASSIFIER][k] for k in SOIL_FIELDS},
        descriptive_percentiles={k: number(f"percentile_{k}") for k in SOIL_FIELDS},
        outside_training_range=[k for k in outside if k in SOIL_FIELDS],
        reference_warning=values["reference_warning"], advice=ADVICE,
        raw_shap_class=shap["class_name"],
        raw_shap_contributions={k: shap["contributions"][k] for k in SOIL_FIELDS})
    moisture = {k: number(k) for k in ("measured_moisture_pct", "simulated_moisture_pct",
                                      "simulated_without_irrigation_pct", "hypothetical_moisture_pct")}
    warning = ("Hypothetical moisture outside configured limits. Prediction withheld."
               if values["moisture_out_of_bounds"] else "")
    return dict(stress=stress, shap=shap, nutrient_assessment=nutrients,
                outside_training_range=outside, irrigation_mm=number("irrigation_mm"),
                moisture_warning=warning, **moisture)


def what_if(observation, *, edits=None, irrigation_mm=None, initial_storage_mm=None,
            effective_rainfall_mm=None, moisture_limits=(0, 100), ppo_path=None):
    """Return original and hypothetical assessments. None uses PPO, zero means no water."""
    # Loading a sample for the entry form does not need torch or SHAP.
    from stable_baselines3 import PPO
    from digital_twin.whatif import INTERPRETATION, WhatIf, effective_rainfall, validated_observation
    from ppo.irrigation import IrrigationTwin

    observed = validated_observation(observation)
    rain = effective_rainfall(observed["rainfall_mm"], effective_rainfall_mm)
    twin = IrrigationTwin(load_rl_data())
    start = initial_storage_mm
    if start is None:
        start = (twin.p.s_min + twin.p.s_max) / 2
    if isinstance(start, bool) or not isinstance(start, Real) or not isfinite(start):
        raise ValueError("Initial storage must be a finite number")
    obs, _ = twin.reset(seed=0, options=dict(
        observation=observed, s0=start, temperature_c=observed["temperature_c"],
        humidity_pct=observed["relative_humidity_pct"], rain_mm=rain))
    if not twin.observation_space.contains(obs) or not all(map(isfinite, obs)):
        raise ValueError("Invalid physical observation")

    analysis = WhatIf()
    path = _policy_path() if ppo_path is None else Path(ppo_path)
    policy = PPO.load(path, device="cpu")
    _check_models(analysis, policy, twin)
    # Neither stress estimates nor soil chemistry enter this five-value vector.
    action = int(policy.predict(obs, deterministic=True)[0])
    _, reward, _, _, info = twin.step(action)
    amount = ACTION_MM[action] if irrigation_mm is None else irrigation_mm
    rows = analysis.compare(observed, edits=edits, irrigation_mm=amount,
                            params=twin.p, s0=start, moisture_limits=moisture_limits,
                            effective_rainfall_mm=rain, single_request=True)
    classes = analysis.model.classes_.tolist()
    original = _assessment(rows.loc["original"], classes)
    scenario = _assessment(rows.loc["scenario"], classes)
    original["hypothetical"] = False
    scenario["hypothetical"] = True
    for assessment in (original, scenario):
        if assessment["moisture_warning"]:
            continue
        inputs = {**observed, **assessment["nutrient_assessment"]["values"],
                  "soil_moisture_pct": assessment["hypothetical_moisture_pct"]}
        x = pd.DataFrame([inputs], columns=FEATURES)
        for name, model in analysis.model.named_estimators_.items():
            probabilities = model.predict_proba(x)[0]
            assessment["stress"][name] = dict(
                prediction=classes[probabilities.argmax()],
                probabilities=dict(zip(classes, probabilities.tolist())))

    simulated = storage_to_moisture(info["storage_next"], twin.p)
    if irrigation_mm is None and not isclose(simulated, scenario["simulated_moisture_pct"]):
        raise RuntimeError("Paired simulation differs from the PPO transition")
    water = dict(total_rainfall_mm=observed["rainfall_mm"], effective_rainfall_mm=rain,
                 initial_storage_mm=info["storage_start"], next_storage_mm=info["storage_next"],
                 measured_moisture_pct=observed["soil_moisture_pct"],
                 initial_simulated_moisture_pct=storage_to_moisture(info["storage_start"], twin.p),
                 simulated_moisture_pct=simulated, irrigation_mm=info["irrigation"],
                 actual_et_mm=info["actual_et"], drainage_mm=info["drainage"],
                 overflow_mm=info["overflow"], reward=reward)
    smoke = any(part.startswith("smoke_") for part in path.parts)
    return dict(scope=analysis.scope, interpretation=INTERPRETATION, inputs=observed,
                dataset_version=analysis.training.attrs["sha256"], model_version=_model_version(path),
                moisture_note="Hypothetical moisture is an unvalidated estimate.",
                moisture_limits_pct=list(moisture_limits),
                ppo=dict(model=f"{path.parent.name}/{path.name}", action=action,
                         irrigation_mm=info["irrigation"], observation=obs.tolist(),
                         warning="Smoke policy for pipeline testing only." if smoke else
                                 "Simulation only. No field validation."),
                ppo_water=water, original=original, scenario=scenario,
                irrigation_source="ppo" if irrigation_mm is None else "user")


def integrated_predict(observation, *, initial_storage_mm=None, effective_rainfall_mm=None,
                       moisture_limits=(0, 100), ppo_path=None):
    """Return the measured-input assessment and the independent PPO water step."""
    result = what_if(observation, initial_storage_mm=initial_storage_mm,
                     effective_rainfall_mm=effective_rainfall_mm,
                     moisture_limits=moisture_limits, ppo_path=ppo_path)
    original = result.pop("original")
    scenario = result.pop("scenario")
    result["original_moisture_warning"] = original["moisture_warning"]
    for key in ("stress", "shap", "nutrient_assessment", "outside_training_range"):
        result[key] = original[key]
    for key in ("simulated_without_irrigation_pct", "hypothetical_moisture_pct", "moisture_warning"):
        result["ppo_water"][key] = scenario[key]
    return result
