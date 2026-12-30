"""Manually observed soil properties, independent of the water balance."""
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

NPK = ("nitrogen_mg_kg", "phosphorus_mg_kg", "potassium_mg_kg")
SOIL_FIELDS = (*NPK, "soil_ph")


@dataclass(frozen=True)
class NutrientState:
    nitrogen_mg_kg: float
    phosphorus_mg_kg: float
    potassium_mg_kg: float
    soil_ph: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= self.soil_ph <= 14:
            raise ValueError("soil_ph must be in [0, 14]")
        amounts = [float(getattr(self, name)) for name in NPK]
        # One kg contains one million mg in total.
        if min(amounts) < 0 or sum(amounts) > 1_000_000:
            raise ValueError("N, P and K must be nonnegative and total at most 1 kg/kg")

    @classmethod
    def from_observation(cls, observation):
        missing = [name for name in SOIL_FIELDS if name not in observation]
        if missing:
            raise ValueError(f"Missing soil fields {missing}")
        return cls(**{name: observation[name] for name in SOIL_FIELDS})

    def edited(self, **changes):
        """Construct a validated scenario without changing the observed state."""
        if set(changes).difference(SOIL_FIELDS):
            raise ValueError("Only N, P, K and pH can be edited here")
        return replace(self, **changes)
