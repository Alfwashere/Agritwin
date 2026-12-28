"""Validate one workbook sheet at a time. Report rows use Excel numbering."""
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd

import config

CLASSIFIER = "Classifier_Data"
TWIN = "DigitalTwin_RL_Data"
KEYS = {CLASSIFIER: ["record_id"], TWIN: ["episode_id", "time_step"]}
WEATHER = {"temperature_c": "\u00b0C", "relative_humidity_pct": "%"}
SCHEMA = {
    CLASSIFIER: {
        "record_id": "ID", "observation_date": "YYYY-MM-DD", "farm_id": "ID",
        **WEATHER, "rainfall_mm": "mm", "soil_moisture_pct": "%", "soil_ph": "pH",
        "nitrogen_mg_kg": "mg/kg", "phosphorus_mg_kg": "mg/kg",
        "potassium_mg_kg": "mg/kg", "crop_stress_label": "class",
    },
    TWIN: {
        "episode_id": "ID", "time_step": "step", "soil_water_storage_start_mm": "mm",
        **WEATHER, "effective_rainfall_mm": "mm", "irrigation_action": "class",
        "irrigation_applied_mm": "mm", "estimated_evapotranspiration_mm": "mm",
        "drainage_mm": "mm", "soil_water_storage_next_mm": "mm",
        "simulated_reward": "unitless",
    },
}
LABELS = {"crop_stress_label": ["Low", "Moderate", "High"],
          "irrigation_action": ["No irrigation", "Low", "Medium", "High"]}
RANGES = {"%": (0, 100), "pH": (0, 14), "\u00b0C": (-90, 60),
          "mm": (0, np.inf), "mg/kg": (0, np.inf), "step": (0, np.inf),
          "unitless": (-np.inf, np.inf)}


class DatasetError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(str(report))


def validate(frame, sheet, units, *, fields=None):
    """Normalize numeric cells in place and return all detected issues."""
    report = {"schema": [], "units": {}, "missing": {}, "invalid": {}, "duplicates": []}
    if frame.empty:
        report["schema"].append("No observations")
    if frame.columns.has_duplicates:
        report["schema"].append("Duplicate headers after mapping")
        return report

    def rows(mask):
        return (np.flatnonzero(mask) + 2).tolist()

    for name, unit in SCHEMA[sheet].items():
        if fields is not None and name not in fields:
            continue
        optional = name == "simulated_reward"
        if name not in frame:
            if not optional:
                report["schema"].append(f"Missing column {name}")
            continue
        if name in units or (unit in RANGES and unit != "step"):
            if units.get(name) != unit:
                report["units"][name] = f"Expected {unit}, got {units.get(name)}"
        values = frame[name]
        missing = values.isna() | values.astype(str).str.strip().eq("")
        if missing.any() and not optional:
            report["missing"][name] = rows(missing)
        if name in LABELS:
            invalid = ~values.isin(LABELS[name])
        elif name == "observation_date":
            invalid = pd.to_datetime(values.astype(str), format="ISO8601", errors="coerce").isna()
        elif unit in RANGES:
            number = pd.to_numeric(values, errors="coerce")
            invalid = ~np.isfinite(number) | ~number.between(*RANGES[unit])
            invalid |= values.map(lambda x: isinstance(x, (bool, np.bool_)))
            if unit == "step":
                invalid |= number.mod(1).ne(0)
            frame[name] = number
        else:
            continue
        if (invalid & ~missing).any():
            report["invalid"][name] = rows(invalid & ~missing)
    keys = KEYS[sheet]
    if set(keys).issubset(frame):
        report["duplicates"] = rows(frame.duplicated(keys, keep=False))
    return report


def load_dataset(sheet=CLASSIFIER, path=None, *, source=None, column_map=None, units=None,
                 allow_missing_features=False):
    source = config.SOURCE if source is None else source
    config.output_dirs(source)
    path = config.DATA_PATH if path is None else config.ROOT / path
    data = path.read_bytes()
    version = sha256(data).hexdigest()
    if source == "real" and config.SAMPLE.exists() and data == config.SAMPLE.read_bytes():
        raise ValueError("The sample workbook cannot be marked real")
    mapping = config.COLUMN_MAP if column_map is None else column_map
    declared = dict(config.UNITS if units is None else units)
    label_note = None
    with pd.ExcelFile(BytesIO(data), engine="openpyxl") as book:
        if sheet not in SCHEMA or sheet not in book.sheet_names:
            raise DatasetError({"schema": [f"Unknown or missing sheet {sheet}"]})
        raw = pd.read_excel(book, sheet, header=None, keep_default_na=False, dtype=object)
        if raw.empty:
            raise DatasetError({"schema": ["Empty sheet"]})
        frame = raw.iloc[1:].copy().reset_index(drop=True)
        frame.columns = [mapping.get(key, key) for key in raw.iloc[0]]
        if "Data_Dictionary" in book.sheet_names:
            dictionary = pd.read_excel(book, "Data_Dictionary")
            if not {"field", "unit"}.issubset(dictionary):
                raise DatasetError({"schema": ["Dictionary requires field and unit"]})
            if sheet == CLASSIFIER and "meaning" in dictionary:
                notes = dictionary.loc[dictionary["field"] == "crop_stress_label", "meaning"].dropna()
                if not notes.empty:
                    label_note = str(notes.iloc[0])
            for key, unit in dictionary[["field", "unit"]].itertuples(index=False, name=None):
                key = mapping.get(key, key)
                if key in SCHEMA[sheet] and key in declared and declared[key] != unit:
                    raise DatasetError({"units": {key: "Conflicting unit declarations"}})
                declared[key] = unit
    report = validate(frame, sheet, declared)
    if sheet == CLASSIFIER and allow_missing_features:
        for name in list(report["missing"]):
            if SCHEMA[sheet][name] in RANGES:
                del report["missing"][name]
    if any(report.values()):
        raise DatasetError(report)
    frame.attrs.update(source=source, sha256=version, path=str(path), sheet=sheet)
    if label_note:
        frame.attrs["label_note"] = label_note
    return frame


def load_rl_data(path=None, **options):
    return load_dataset(TWIN, path, **options)
