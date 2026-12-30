"""Compare one manual observation with independent sample-data, simulation-based edits."""
import argparse
from dataclasses import asdict
from math import isfinite
from numbers import Real

import pandas as pd

from classifier import FEATURES, features
from classifier.predict import load_ensemble
from dataset import load_dataset
from .nutrients import NPK, SOIL_FIELDS, NutrientState
from .soil_water_model import (ACTION_MM, SoilWaterParams, evapotranspiration,
                               storage_to_moisture, transition)


def paired_moisture(observed, irrigation_mm, params, s0):
    """One physical step per branch with identical storage, weather and ET demand."""
    storage_to_moisture(params.s_max, params)  # Check the full conversion range.
    et = evapotranspiration(observed["temperature_c"], observed["relative_humidity_pct"], params)
    rain = observed["rainfall_mm"]  # Assumed fully effective for this comparison.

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
        self.scope = meta["scope"]
        self.reference = features(self.training)
        self.minimum = self.reference.min()
        self.maximum = self.reference.max()

    def compare(self, observation, *, edits=None, irrigation_mm=ACTION_MM[2],
                params=SoilWaterParams(), s0=None, moisture_limits=(0.0, 100.0)):
        """Accept a manual mapping or sample row. Edits are absolute soil values."""
        if s0 is None:
            s0 = (params.s_min + params.s_max) / 2
        lower, upper = moisture_limits
        for value in (irrigation_mm, s0, lower, upper):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError("Irrigation, storage and moisture limits must be finite numbers")
        if irrigation_mm < 0 or not 0 <= lower < upper <= 100:
            raise ValueError("Require nonnegative irrigation and moisture limits within [0, 100]")

        observed = features(pd.DataFrame([dict(observation)])).iloc[0]
        if observed.isna().any():
            raise ValueError("A complete observation is required for what-if analysis")
        observed = observed.to_dict()
        state = NutrientState.from_observation(observed)
        measured = observed["soil_moisture_pct"]
        control, irrigated = paired_moisture(observed, irrigation_mm, params, s0)

        rows = []
        for name, soil, amount in scenarios(state, self.reference, irrigation_mm, edits):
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
        self._score(result)
        return result.drop(columns="soil_moisture_pct")

    def _score(self, result):
        """Keep invalid estimates for review and leave their scores missing."""
        valid = ~result.moisture_out_of_bounds
        result["prediction"] = pd.NA
        probabilities = pd.DataFrame(index=result.index, columns=self.model.classes_, dtype=float)
        if valid.any():
            x = features(result.loc[valid])
            probabilities.loc[valid] = self.model.predict_proba(x)
            result.loc[valid, "prediction"] = probabilities.loc[valid].idxmax(axis=1)
        for label in self.model.classes_:
            result[f"probability_{label}"] = probabilities[label]
            baseline = probabilities.at["original", label]
            result[f"delta_{label}_pp"] = 100 * (probabilities[label] - baseline)


def print_comparison(record_id, result):
    original = result.loc["original"]
    print(f"{original.scope} | {record_id} | one physical step")
    print(f"Start {original.initial_storage_mm:g} mm | {original.temperature_c:g} C | "
          f"RH {original.relative_humidity_pct:g}% | rain {original.rainfall_mm:g} mm")
    print(f"Measured moisture {original.measured_moisture_pct:g}% | "
          f"simulated without irrigation {original.simulated_without_irrigation_pct:.3f}%")
    print("Hypothetical moisture is an unvalidated estimate. N, P and K are in mg/kg.")
    headings = dict(nitrogen_mg_kg="N", phosphorus_mg_kg="P", potassium_mg_kg="K",
                    soil_ph="pH", irrigation_mm="Water mm", simulated_moisture_pct="Simulated %",
                    hypothetical_moisture_pct="Hypothetical %")
    print(result[list(headings)].rename(columns=headings).to_string(float_format="{:.3f}".format))
    print("\nStress prediction and change in uncalibrated RF-GB probabilities vs original (pp)")
    changes = result.filter(regex="^delta_").rename(columns=lambda k: k[6:-3])
    changes.insert(0, "prediction", result.prediction)
    print(changes.to_string(float_format="{:+.3f}".format, na_rep="--"))
    for name, row in result.iterrows():
        if row.moisture_out_of_bounds:
            print(f"{name} | moisture out of bounds, prediction withheld")
        if row.outside_training_range:
            print(f"{name} | outside training range | {row.outside_training_range}")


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
