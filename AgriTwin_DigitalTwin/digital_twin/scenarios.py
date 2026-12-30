"""Paired sample-based experiments. All scenario settings are assumptions."""
import argparse
from dataclasses import asdict, dataclass
import json

import pandas as pd

import config
from dataset import load_rl_data
from .farm_environment import FarmDigitalTwin
from .soil_water_model import SoilWaterParams
from .weather_model import ScenarioWeather, WeatherModel


@dataclass(frozen=True)
class Scenario:
    action: int = 1
    rain_factor: float = 1.0
    extra_rain_mm: float = 0.0
    warming_c: float = 0.0
    initial_fraction: float | None = None


SCENARIOS = {
    "normal": Scenario(),
    "low_rain": Scenario(rain_factor=0.2),
    "heavy_rain": Scenario(extra_rain_mm=30),
    "drought": Scenario(action=0, rain_factor=0),
    "high_temperature": Scenario(warming_c=10),
    "low_moisture": Scenario(initial_fraction=0.05),
    "excess_moisture": Scenario(initial_fraction=1.0),
    "no_irrigation": Scenario(action=0),
    "irrigation_10mm": Scenario(action=2),
    "irrigation_15mm": Scenario(action=3),
}


def compare(data, params=SoilWaterParams(), horizon=30, seed=42, initial=None):
    weather = WeatherModel(data)
    rows = []
    for name, scenario in SCENARIOS.items():
        options = dict(initial or {})
        if scenario.initial_fraction is not None:
            span = params.s_max - params.s_min
            options["s0"] = params.s_min + scenario.initial_fraction * span
        forcing = ScenarioWeather(weather, scenario.rain_factor, scenario.extra_rain_mm,
                                  scenario.warming_c)
        for mode in ("legacy", "physical"):
            env = FarmDigitalTwin(forcing, params, horizon, mode=mode)
            obs, _ = env.reset(seed=seed, options=options)
            for step in range(1, horizon + 1):
                moisture = float(obs[1])
                obs, _, _, _, info = env.step(scenario.action)
                rows.append(dict(scope=f"{data.attrs['source']}-data, simulation-based",
                                 scenario=name, step=step, moisture_start_pct=moisture,
                                 moisture_next_pct=float(obs[1]), **info))
    return pd.DataFrame(rows)


def summarize(rows):
    return rows.groupby(["scope", "scenario", "mode"], sort=False).agg(
        final_storage_mm=("storage_next", "last"), rain_mm=("rain", "sum"),
        irrigation_mm=("irrigation", "sum"), et_charged_mm=("et", "sum"),
        drainage_mm=("drainage", "sum"), overflow_mm=("overflow", "sum"),
        max_abs_residual_mm=("residual", lambda s: s.abs().max()),
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--s0", type=float)
    args = parser.parse_args()
    data = load_rl_data()
    params = SoilWaterParams()
    initial = {} if args.s0 is None else {"s0": args.s0}
    rows = compare(data, params, args.horizon, args.seed, initial)
    summary = summarize(rows)
    out = config.RESULTS / "digital_twin"
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "transitions.csv", index=False)
    summary.to_csv(out / "comparison.csv", index=False)
    settings = dict(scope=rows.scope.iloc[0], dataset_sha256=data.attrs["sha256"],
                    parameters=asdict(params), **vars(args),
                    scenarios={k: asdict(v) for k, v in SCENARIOS.items()})
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
