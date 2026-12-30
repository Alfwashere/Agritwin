"""Compare one manual observation with independent sample-data, simulation-based edits."""
import argparse
from dataclasses import asdict
from math import isfinite
from numbers import Real

import pandas as pd

import config
from classifier import FEATURES, features
from classifier.calibration import calibrate, load_calibrator
from classifier.explainability import explain
from classifier.predict import load_ensemble
from dataset import load_dataset
from .nutrients import NPK, SOIL_FIELDS, NutrientState
from .soil_water_model import (ACTION_MM, SoilWaterParams, evapotranspiration,
                               storage_to_moisture, transition)

INTERPRETATION = ("Model sensitivity on synthetic sample labels. "
                  "No physical nutrient dynamics or causal effects are inferred.")
ADVICE = "Confirm with a soil test and a qualified agricultural adviser."


def validated_observation(observation):
    row = features(pd.DataFrame([dict(observation)])).iloc[0]
    if row.isna().any():
        raise ValueError("A complete observation is required for what-if analysis")
    return row.to_dict()


def effective_rainfall(total, effective=None):
    """Assume all rain is effective unless a smaller depth is provided."""
    if effective is None:
        return total
    if (isinstance(effective, bool) or not isinstance(effective, Real)
            or not 0 <= effective <= total):
        raise ValueError("Effective rainfall must be between zero and total rainfall")
    return float(effective)


def paired_moisture(observed, irrigation_mm, params, s0, effective_rainfall_mm=None):
    """One physical step per branch with identical storage, weather and ET demand."""
    storage_to_moisture(params.s_max, params)  # Check the full conversion range.
    et = evapotranspiration(observed["temperature_c"], observed["relative_humidity_pct"], params)
    rain = effective_rainfall(observed["rainfall_mm"], effective_rainfall_mm)

    def simulate(amount):
        step = transition(s0, rain, amount, et, params, mode="physical")
        return storage_to_moisture(step.storage_next, params)

    return simulate(0.0), simulate(irrigation_mm)


def scenarios(state, reference, irrigation_mm, edits):
    """Yield (name, soil state, irrigation). Every edit starts at the original."""
    yield "original", state, 0.0
    combined = {}
    for field in NPK:
        value = getattr(state, field)
        low, high = reference[field].min(), reference[field].max()
        # Move halfway to the sample endpoint, or continue beyond it.
        up = (value + high) / 2 if value < high else value + (high - low) / 2
        down = (value + low) / 2 if value > low else value / 2
        name = field.removesuffix("_mg_kg")
        yield f"{name}_up", state.edited(**{field: up}), 0.0
        yield f"{name}_down", state.edited(**{field: down}), 0.0
        combined[field] = up

    ph = reference.soil_ph.median()
    if ph == state.soil_ph:
        ph = reference.soil_ph.max()
    yield "ph_change", state.edited(soil_ph=ph), 0.0
    yield "combined_npk", state.edited(**combined), 0.0
    yield "irrigation_only", state, irrigation_mm
    target = state.edited(**(edits or reference[list(NPK)].median().to_dict()))
    yield "nutrient_only", target, 0.0
    yield "irrigation_plus_nutrients", target, irrigation_mm
    elevated = reference[list(NPK)].max().to_dict()
    yield "elevated_concentrations", state.edited(**elevated), 0.0


class WhatIf:
    """Use the saved RF-GB pipelines and ranges from their verified training sheet."""

    def __init__(self):
        self.training = load_dataset(allow_missing_features=True)
        if self.training.attrs["source"] != "sample":
            raise ValueError("whatif requires the sample workbook and sample ensemble")
        self.model, meta = load_ensemble(self.training)
        self.calibrators = load_calibrator(self.training, self.model)
        self.scope = meta["scope"]
        self.reference = features(self.training)
        self.minimum = self.reference.min()
        self.maximum = self.reference.max()

    def compare(self, observation, *, edits=None, irrigation_mm=ACTION_MM[2],
                params=SoilWaterParams(), s0=None, moisture_limits=(0.0, 100.0),
                effective_rainfall_mm=None, single_request=False):
        """Accept a manual mapping or sample row. Edits are absolute soil values."""
        if s0 is None:
            s0 = (params.s_min + params.s_max) / 2
        lower, upper = moisture_limits
        for value in (irrigation_mm, s0, lower, upper):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError("Irrigation, storage and moisture limits must be finite numbers")
        if irrigation_mm < 0 or not 0 <= lower < upper <= 100:
            raise ValueError("Require nonnegative irrigation and moisture limits within [0, 100]")

        observed = validated_observation(observation)
        state = NutrientState.from_observation(observed)
        measured = observed["soil_moisture_pct"]
        control, irrigated = paired_moisture(observed, irrigation_mm, params, s0,
                                            effective_rainfall_mm)

        rows = []
        if single_request:
            cases = [("original", state, 0.0),
                     ("scenario", state.edited(**(edits or {})), irrigation_mm)]
        else:
            cases = scenarios(state, self.reference, irrigation_mm, edits)
        for name, soil, amount in cases:
            simulated = irrigated if amount else control
            hypothetical = measured + (simulated - control)
            inputs = {**observed, **asdict(soil), "soil_moisture_pct": hypothetical}
            outside = [key for key in FEATURES
                       if not self.minimum[key] <= inputs[key] <= self.maximum[key]]
            rows.append(dict(
                scenario=name, scope=self.scope, **inputs, irrigation_mm=amount,
                initial_storage_mm=s0, measured_moisture_pct=measured,
                simulated_without_irrigation_pct=control, simulated_moisture_pct=simulated,
                hypothetical_moisture_pct=hypothetical,
                moisture_out_of_bounds=not lower <= hypothetical <= upper,
                outside_training_range=", ".join(outside),
            ))

        result = pd.DataFrame(rows).set_index("scenario")
        result["interpretation"] = INTERPRETATION
        result["advice"] = ADVICE
        self._describe(result)
        self._score(result)
        return result.drop(columns="soil_moisture_pct")

    def _describe(self, result):
        """Descriptive percentile is the percentage of sample values at or below the input."""
        for field in FEATURES:
            sample = self.reference[field].dropna()
            result[f"percentile_{field}"] = result[field].map(lambda v: 100 * sample.le(v).mean())

        warnings = {name: [] for name in result.index}
        for field, bounds in config.SOIL_REFERENCE_RANGES.items():
            low, high = bounds
            if field not in SOIL_FIELDS or not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError(f"Invalid institution reference range for {field}")
            for name, value in result[field].items():
                if value < low:
                    warnings[name].append(f"{field} below {low}")
                elif value > high:
                    warnings[name].append(f"{field} above {high}")
        result["reference_warning"] = [", ".join(items) for items in warnings.values()]

    def _score(self, result):
        """Keep invalid estimates for review and leave their scores missing."""
        valid = ~result.moisture_out_of_bounds
        raw = pd.DataFrame(index=result.index, columns=self.model.classes_, dtype=float)
        calibrated = raw.copy()
        if valid.any():
            x = features(result.loc[valid])
            scores = self.model.predict_proba(x)
            raw.loc[valid] = scores
            calibrated.loc[valid] = calibrate(self.calibrators, scores)
        for prefix, probabilities in (("", raw), ("calibrated_", calibrated)):
            prediction = prefix + "prediction"
            result[prediction] = pd.NA
            if valid.any():
                result.loc[valid, prediction] = probabilities.loc[valid].idxmax(axis=1)
            for label in self.model.classes_:
                result[f"{prefix}probability_{label}"] = probabilities[label]
                baseline = probabilities.at["original", label]
                result[f"{prefix}delta_{label}_pp"] = 100 * (probabilities[label] - baseline)

        # Use one class and one seeded background even if the predicted class changes.
        result["shap_class"] = result.at["original", "prediction"]
        result["shap_base"] = float("nan")
        for field in FEATURES:
            result[f"shap_{field}"] = float("nan")
        if valid.at["original"]:
            label = result.at["original", "prediction"]
            j = list(self.model.classes_).index(label)
            values, _ = explain(self.model, self.training, x)
            result.loc[valid, "shap_base"] = values.base_values[:, j]
            for i, field in enumerate(FEATURES):
                result.loc[valid, f"shap_{field}"] = values.values[:, i, j]


def print_comparison(record_id, result):
    original = result.loc["original"]
    print(f"{original.scope} | {record_id} | one physical step")
    print(INTERPRETATION)
    print(f"Start {original.initial_storage_mm:g} mm | {original.temperature_c:g} C | "
          f"RH {original.relative_humidity_pct:g}% | rain {original.rainfall_mm:g} mm")
    print(f"Measured moisture {original.measured_moisture_pct:g}% | "
          f"simulated without irrigation {original.simulated_without_irrigation_pct:.3f}%")
    print("Hypothetical moisture is an unvalidated estimate. N, P and K are in mg/kg.")
    headings = dict(nitrogen_mg_kg="N", phosphorus_mg_kg="P", potassium_mg_kg="K",
                    soil_ph="pH", irrigation_mm="Water mm", simulated_moisture_pct="Simulated %",
                    hypothetical_moisture_pct="Hypothetical %")
    print(result[list(headings)].rename(columns=headings).to_string(float_format="{:.3f}".format))
    for prefix, title in (("", "Raw RF-GB"), ("calibrated_", "Calibrated")):
        print(f"\n{title} probabilities (%) and changes vs original (percentage points)")
        table = pd.DataFrame({"Prediction": result[prefix + "prediction"]})
        for label in ("Low", "Moderate", "High"):
            table[label] = 100 * result[f"{prefix}probability_{label}"]
            table[f"d{label}"] = result[f"{prefix}delta_{label}_pp"]
        print(table.to_string(float_format="{:.3f}".format, na_rep="--"))

    print("\nSample percentiles (descriptive only, percentage at or below each input)")
    names = {**headings, "temperature_c": "Temp", "relative_humidity_pct": "RH",
             "rainfall_mm": "Rain", "soil_moisture_pct": "Moisture"}
    ranks = {names[k]: result[f"percentile_{k}"] for k in FEATURES}
    print(pd.DataFrame(ranks).to_string(float_format="{:.1f}".format))
    if pd.notna(original.shap_class):
        print(f"\nSHAP for raw RF-GB {original.shap_class} stress only (percentage points)")
        soil = {names[k]: 100 * result[f"shap_{k}"] for k in SOIL_FIELDS}
        print(pd.DataFrame(soil).to_string(float_format="{:+.3f}".format, na_rep="--"))
    else:
        print("SHAP unavailable because the original has no valid prediction.")
    for name, row in result.iterrows():
        if row.moisture_out_of_bounds:
            print(f"{name} | moisture out of bounds, prediction withheld")
        if row.outside_training_range:
            print(f"{name} | outside training range | {row.outside_training_range}")
        if row.reference_warning:
            print(f"{name} | institution reference | {row.reference_warning}")
    print(ADVICE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-id", help="Sample record ID (default first row)")
    parser.add_argument("--irrigation-mm", type=float, default=ACTION_MM[2])
    parser.add_argument("--s0", type=float, help="Initial storage in mm (default midpoint)")
    parser.add_argument("--moisture-limits", nargs=2, type=float, default=(0, 100),
                        metavar=("MIN", "MAX"), help="Allowed hypothetical moisture in percent")
    for field in SOIL_FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), type=float,
                            help="Absolute edit for nutrient-only and irrigation-plus-nutrients")
    args = parser.parse_args(argv)
    try:
        analysis = WhatIf()
        data = analysis.training
        if args.record_id is not None:
            data = data.loc[data.record_id == args.record_id]
            if data.empty:
                parser.error(f"Unknown sample record {args.record_id}")
        observation = data.iloc[0]
        edits = {k: vars(args)[k] for k in SOIL_FIELDS if vars(args)[k] is not None}
        result = analysis.compare(observation, irrigation_mm=args.irrigation_mm,
                                  s0=args.s0, edits=edits, moisture_limits=args.moisture_limits)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    print_comparison(observation.record_id, result)
