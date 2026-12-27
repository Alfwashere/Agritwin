"""Phase 5: unit scenarios + replay of the 160 recorded transitions.
Runs without gymnasium. Usage: python -m experiments.validation"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from digital_twin.soil_water_model import SoilWaterParams, water_balance, evapotranspiration
from digital_twin.weather_model import load_rl_data

P = SoilWaterParams()


def scenario_tests():
    r = {}
    s, _ = water_balance(30, 0, 0, 1.5, P);  r["no rain, no irrigation -> storage falls"] = s < 30
    s, _ = water_balance(30, 10, 0, 1.5, P); r["rain raises storage"] = s > 30
    s, _ = water_balance(30, 0, 10, 1.5, P); r["irrigation raises storage"] = s > 30
    s, _ = water_balance(30, 0, 0, 3.0, P);  s2, _ = water_balance(30, 0, 0, 1.0, P)
    r["higher ET lowers storage"] = s < s2
    s, d = water_balance(58, 20, 15, 1.5, P)
    r["cap: storage never exceeds s_max"] = s == P.s_max
    r["overflow produces drainage"] = d > 0
    s, d = water_balance(30, 5, 5, 1.5, P); r["no drainage below capacity"] = d == 0
    s, _ = water_balance(1, 0, 0, 5, P);    r["storage never negative"] = s >= 0
    return r


def replay(df=None):
    if df is None:
        df = load_rl_data(ROOT / "dataset" / "AgriTwin_Sample_Dataset.xlsx")
    sim, drn = [], []
    for row in df.itertuples():
        et = row.estimated_evapotranspiration_mm  # use recorded ET to isolate the balance rule
        s, d = water_balance(row.soil_water_storage_start_mm, row.effective_rainfall_mm,
                             row.irrigation_applied_mm, et, P)
        sim.append(s); drn.append(d)
    df = df.assign(sim_next=sim, sim_drain=drn)
    df["err_storage"] = df.sim_next - df.soil_water_storage_next_mm
    df["err_drain"] = df.sim_drain - df.drainage_mm
    # Naive equation from the paper, with the RECORDED drainage, for comparison
    naive = (df.soil_water_storage_start_mm + df.effective_rainfall_mm + df.irrigation_applied_mm
             - df.estimated_evapotranspiration_mm - df.drainage_mm)
    df["err_naive"] = naive - df.soil_water_storage_next_mm
    return df


def et_check(df):
    pred = [evapotranspiration(t, h, P) for t, h in zip(df.temperature_c, df.relative_humidity_pct)]
    return float(np.max(np.abs(np.array(pred) - df.estimated_evapotranspiration_mm)))


def main():
    print("Scenario tests")
    for k, v in scenario_tests().items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    df = replay()
    n = len(df)
    print(f"\nReplay of {n} recorded transitions (tolerance 0.011 mm, rounding)")
    print(f"  Storage match (capped model): {(df.err_storage.abs() < 0.011).sum()}/{n}, max |err| {df.err_storage.abs().max():.3f} mm")
    print(f"  Drainage match:               {(df.err_drain.abs() < 0.02).sum()}/{n}, max |err| {df.err_drain.abs().max():.3f} mm")
    print(f"  Plain equation S+R+I-ET-D:    {(df.err_naive.abs() < 0.011).sum()}/{n} match "
          f"(fails on {(df.err_naive.abs() >= 0.011).sum()} capped rows)")
    print(f"  ET formula max |err| vs recorded: {et_check(df):.3f} mm")
    ok = all(scenario_tests().values()) and (df.err_storage.abs() < 0.011).all()
    print("\nOVERALL:", "PASS" if ok else "FAIL")
    return df


if __name__ == "__main__":
    main()
