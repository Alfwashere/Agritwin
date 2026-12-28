"""Shared input contract for training and prediction."""
from dataset import CLASSIFIER, SCHEMA, DatasetError, validate

FEATURES = [
    "temperature_c", "relative_humidity_pct", "rainfall_mm", "soil_moisture_pct",
    "soil_ph", "nitrogen_mg_kg", "phosphorus_mg_kg", "potassium_mg_kg",
]
TARGET = "crop_stress_label"


def features(frame):
    """Check canonical measurements, allowing partial rows for imputation."""
    missing = set(FEATURES) - set(frame.columns)
    if missing or frame.columns.has_duplicates or frame.empty:
        raise ValueError(f"Expected unique feature headers and observations. Missing {sorted(missing)}")
    x = frame[FEATURES].copy()
    report = validate(x, CLASSIFIER, SCHEMA[CLASSIFIER], fields=FEATURES)
    if report["invalid"] or x.isna().all(axis=1).any():
        raise DatasetError({"invalid": report["invalid"], "empty_rows": x.index[x.isna().all(axis=1)].tolist()})
    return x
