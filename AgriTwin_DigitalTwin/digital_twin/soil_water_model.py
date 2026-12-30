"""Soil-water balance model (pure Python, no RL dependencies).

Legacy coefficients were INFERRED from AgriTwin_Sample_Dataset.xlsx (sheet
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
from math import isfinite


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
    # Illustrative conversion assumptions only, independent of sample fits.
    root_depth_mm: float = 300.0
    moisture_at_min_pct: float = 10.0

    def __post_init__(self):
        if not all(isfinite(v) for v in vars(self).values()):
            raise ValueError("Parameters must be finite")
        if not 0 <= self.s_min < self.s_max or self.reward_scale <= 0 or self.et_min < 0:
            raise ValueError("Invalid storage limits, reward scale or ET floor")
        if not 0 <= self.eta_irr <= 1 or not 0 <= self.drain_frac <= 1:
            raise ValueError("Efficiency and drainage fraction must be in [0, 1]")
        if self.root_depth_mm <= 0 or not 0 <= self.moisture_at_min_pct < 100:
            raise ValueError("Invalid root depth or moisture reference")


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


@dataclass(frozen=True)
class WaterStep:
    storage_next: float
    actual_et: float
    drainage: float
    overflow: float
    residual: float


def storage_to_moisture(s, p=SoilWaterParams()):
    """Assumed volumetric percent in a uniform root zone, referenced to s_min."""
    if not p.s_min <= s <= p.s_max:
        raise ValueError("Storage outside configured bounds")
    pct = p.moisture_at_min_pct + 100 * (s - p.s_min) / p.root_depth_mm
    if pct > 100:
        raise ValueError("Storage range exceeds assumed root-zone capacity")
    return pct


def transition(s, rain, irrigation, et, p=SoilWaterParams(), mode="physical"):
    """Depths in mm per step. ET argument is demand. Residual is unaccounted water."""
    if not p.s_min <= s <= p.s_max:
        raise ValueError("Storage outside configured bounds")
    if not all(isfinite(v) and v >= 0 for v in (rain, irrigation, et)):
        raise ValueError("Rain, irrigation and ET must be finite and nonnegative")
    total = s + rain + p.eta_irr * irrigation
    if mode == "legacy":
        # Original clipping omitted overflow and charged the full ET demand.
        next_s, drainage = water_balance(s, rain, irrigation, et, p)
        actual_et, overflow = et, 0.0
    elif mode == "physical":
        actual_et = min(et, total - p.s_min)
        remaining = total - actual_et
        excess = max(0.0, remaining - p.s_max)
        drainage = p.drain_frac * excess
        overflow = excess - drainage
        next_s = max(p.s_min, min(p.s_max, remaining))
    else:
        raise ValueError("Mode must be legacy or physical")
    residual = total - actual_et - drainage - overflow - next_s
    return WaterStep(next_s, actual_et, drainage, overflow, residual)
