"""Soil-water balance model (pure Python, no RL dependencies).

Parameters below were INFERRED from AgriTwin_Sample_Dataset.xlsx (sheet
DigitalTwin_RL_Data), not taken from agronomic references. Replace them with
documented, referenced values before making physical claims in the paper.

Inferred transition rule (reproduces all 160 recorded transitions):
    pre  = S + R + eta * I - ET
    D    = drain_frac * max(0, pre - S_max)          # drainage only on overflow
    S'   = min(S_max, pre - D)                       # hard storage cap
Note: the plain equation S' = S + R + I - ET - D holds only when pre <= S_max.
When pre > S_max the recorded S' is further truncated to S_max.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SoilWaterParams:
    s_max: float = 60.0          # mm, storage cap (dataset max)
    eta_irr: float = 1.0         # irrigation efficiency (dataset implies 1.0)
    drain_frac: float = 0.35     # fraction of overflow drained (fitted)
    s_target: float = 38.0       # mm, reward peak (fitted)
    reward_scale: float = 19.0   # mm, reward slope 1/19 per mm (fitted)
    reward_base: float = 2.0
    water_penalty: float = 0.08  # reward per mm irrigation (fitted)
    et_min: float = 1.0          # mm, ET floor
    et_a: float = -0.0555        # ET = max(et_min, a + b*T + c*RH) (fitted)
    et_b: float = 0.10024
    et_c: float = -0.025045
    s_min: float = 0.0


ACTION_NAMES = ["No irrigation", "Low", "Medium", "High"]
ACTION_MM = [0.0, 5.0, 10.0, 15.0]


def evapotranspiration(temp_c, rh_pct, p: SoilWaterParams = SoilWaterParams()):
    return max(p.et_min, p.et_a + p.et_b * temp_c + p.et_c * rh_pct)


def water_balance(s, rain, irrigation, et, p: SoilWaterParams = SoilWaterParams()):
    """One transition. Returns (s_next, drainage_mm)."""
    pre = s + rain + p.eta_irr * irrigation - et
    drainage = p.drain_frac * max(0.0, pre - p.s_max)
    s_next = min(p.s_max, pre - drainage)
    s_next = max(p.s_min, s_next)
    return s_next, drainage


def reward(s_next, irrigation, p: SoilWaterParams = SoilWaterParams()):
    return (p.reward_base - abs(s_next - p.s_target) / p.reward_scale
            - p.water_penalty * irrigation)
