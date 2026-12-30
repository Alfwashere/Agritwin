"""Outer-farm predictions and paired model sensitivity. Never perturb training rows."""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

import config
from classifier import FEATURES, TARGET, features
from classifier.calibration import calibrate, fit_sigmoids
from classifier.explainability import explain, load_training
from digital_twin.nutrients import NPK, SOIL_FIELDS
from digital_twin.soil_water_model import SoilWaterParams
from digital_twin.whatif import paired_moisture


def cases(reference, test):
    """Create aligned blocks. All three water comparisons share one deterministic pair."""
    yield "original", "original", test
    for field in SOIL_FIELDS:
        for q in config.SWEEP_QUANTILES:
            value = reference[field].quantile(q)
            yield field, f"q{q:g}", test.assign(**{field: value})
    npk = reference[list(NPK)]
    target = npk.quantile(config.NPK_QUANTILE).to_dict()
    params = SoilWaterParams()
    start = (params.s_min + params.s_max) / 2
    water = config.SENSITIVITY_IRRIGATION_MM
    pairs = [paired_moisture(row, water, params, start) for _, row in test.iterrows()]
    estimate = test.soil_moisture_pct + np.array([wet - dry for dry, wet in pairs])
    irrigated = test.assign(soil_moisture_pct=estimate)
    yield "paired", "irrigation", irrigated
    yield "paired", "nutrients", test.assign(**target)
    yield "paired", "combined", irrigated.assign(**target)
    high = npk.max() + config.ELEVATED_SPAN * (npk.max() - npk.min())
    yield "extrapolation", "elevated_NPK", test.assign(**high.to_dict())


def refit(template, train, depths, seed):
    # clone clears all fitted trees and imputer statistics. Restore outer-fold
    # settings before fitting either the inner calibration or outer model.
    vote = clone(template)
    if set(depths) != set(dict(vote.estimators)):
        raise ValueError("Missing or unexpected estimator in saved fold settings")
    for name, depth in depths.items():
        vote.set_params(**{name + "__model__max_depth": depth,
                           name + "__model__random_state": seed})
    x, y = features(train), train[TARGET]
    inner = cross_val_predict(vote, x, y, groups=train.farm_id, cv=LeaveOneGroupOut(),
                              method="predict_proba")
    vote.fit(x, y)
    return vote, fit_sigmoids(inner, y, vote.classes_)


def predict_fold(vote, calibrators, train, test, saved):
    if set(train.farm_id) & set(test.farm_id):
        raise ValueError("Held-out farm found in training rows")
    x = features(test)
    reference = features(train)
    blocks = []
    for kind, level, inputs in cases(reference, x):
        outside = (inputs.lt(reference.min()) | inputs.gt(reference.max()))
        flags = outside.apply(lambda r: ",".join(r.index[r]), axis=1)
        blocks.append(inputs.assign(kind=kind, level=level, outside=flags,
                                    record_id=test.record_id, farm=test.farm_id))
    rows = pd.concat(blocks, ignore_index=True)
    rows["valid"] = (rows.soil_moisture_pct.between(0, 100)
                     & rows[list(NPK)].sum(axis=1).le(1_000_000))
    if not rows.valid.iloc[:len(test)].all():
        raise ValueError("Original observation outside physical input limits")
    valid = rows.valid
    inputs = features(rows.loc[valid])
    explanations, background = explain(vote, train, inputs, seed=config.SENSITIVITY_SEED)
    if set(background.farm_id) & set(test.farm_id):
        raise ValueError("Held-out farm found in SHAP background")
    classes = vote.classes_
    raw = vote.predict_proba(inputs)
    calibrated = calibrate(calibrators, raw)
    n = len(x)
    baseline = test[["record_id", TARGET]].rename(columns={TARGET: "actual"}).copy()
    baseline["farm"] = test.farm_id
    predictions = []
    scores = {name: model.predict_proba(x) for name, model in vote.named_estimators_.items()}
    scores.update(soft_voting=raw[:n], calibrated=calibrated[:n])
    for name, probs in scores.items():
        labels = classes[probs.argmax(axis=1)]
        if name != "calibrated" and saved is not None:
            np.testing.assert_array_equal(labels, saved.loc[test.record_id, name])
        pred = baseline.assign(model=name, predicted=labels)
        pred[classes] = probs
        predictions.append(pred)

    # Every block preserves the original record order. Compare the same class
    # before and after, even when the winning label changes.
    original = np.arange(len(rows))[valid] % n
    for prefix, probabilities in (("raw", raw), ("cal", calibrated)):
        rows.loc[valid, prefix + "_changed"] = (
            probabilities.argmax(axis=1) != probabilities[original].argmax(axis=1)).astype(float)
        for j, label in enumerate(classes):
            rows.loc[valid, f"{prefix}_{label}_pp"] = 100 * (
                probabilities[:, j] - probabilities[original, j])
    local = []
    for j, label in enumerate(classes):
        values = explanations.values[:, :, j]
        frame = baseline.assign(label=label, base=explanations.base_values[:n, j])
        frame[FEATURES] = values[:n]
        local.append(frame)
        for field in SOIL_FIELDS:
            v = values[:, FEATURES.index(field)]
            rows.loc[valid, f"shap_{field}_{label}_pp"] = 100 * (v - v[original])
    return pd.concat(predictions), pd.concat(local), rows


def collect():
    template, data, meta = load_training()
    if features(data).isna().any().any():
        raise ValueError("Sensitivity requires complete manual observations")
    folder = config.RESULTS / "classifier"
    if json.loads((folder / "metadata.json").read_text(encoding="utf-8")) != meta:
        raise ValueError("Fold settings and saved classifier have different training metadata")
    depths = pd.read_csv(folder / "per_fold.csv").query("model == 'soft_voting'").set_index("held_out_farm")
    saved_path = folder / "out_of_fold.csv"
    saved = pd.read_csv(saved_path).set_index("record_id") if saved_path.exists() else None
    folds = []
    grids = []
    for i, j in LeaveOneGroupOut().split(data, groups=data.farm_id):
        train, test = data.iloc[i], data.iloc[j]
        farm = test.farm_id.iloc[0]
        print(f"{meta['scope']} | holding out {farm}", flush=True)
        if (depths.at[farm, "train_rows"] != len(train)
                or depths.at[farm, "test_rows"] != len(test)):
            raise ValueError(f"Saved fold does not match workbook for {farm}")
        settings = json.loads(depths.at[farm, "selected_depths"])
        vote, calibrators = refit(template, train, settings, meta["seed"])
        folds.append(predict_fold(vote, calibrators, train, test, saved))
        for field in SOIL_FIELDS:
            for q in config.SWEEP_QUANTILES:
                grids.append(dict(farm=farm, feature=field, quantile=q,
                                  value=train[field].quantile(q), minimum=train[field].min(),
                                  maximum=train[field].max(), train_rows=len(train)))
    predictions, local, sensitivity = [pd.concat(parts, ignore_index=True) for parts in zip(*folds)]
    return dict(predictions=predictions, shap_values=local, sensitivity=sensitivity,
                grids=pd.DataFrame(grids)), meta
