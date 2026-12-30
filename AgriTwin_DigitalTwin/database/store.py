"""Keep each observation and its inference together. Scenarios have a separate write path."""
from contextlib import contextmanager
from datetime import date, datetime, timezone
import json
import sqlite3

from classifier import FEATURES


SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY,
    farm_id TEXT NOT NULL CHECK (length(trim(farm_id)) > 0),
    observation_date TEXT NOT NULL,
    value_source TEXT NOT NULL CHECK (value_source IN ('Soil test', 'Estimate')),
    sample_record_id TEXT,
    temperature_c REAL NOT NULL,
    relative_humidity_pct REAL NOT NULL CHECK (relative_humidity_pct BETWEEN 0 AND 100),
    rainfall_mm REAL NOT NULL CHECK (rainfall_mm >= 0),
    soil_moisture_pct REAL NOT NULL CHECK (soil_moisture_pct BETWEEN 0 AND 100),
    nitrogen_mg_kg REAL NOT NULL CHECK (nitrogen_mg_kg >= 0),
    phosphorus_mg_kg REAL NOT NULL CHECK (phosphorus_mg_kg >= 0),
    potassium_mg_kg REAL NOT NULL CHECK (potassium_mg_kg >= 0),
    soil_ph REAL NOT NULL CHECK (soil_ph BETWEEN 0 AND 14),
    analysed_at TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    analysis_json TEXT NOT NULL CHECK (json_valid(analysis_json)),
    CHECK (nitrogen_mg_kg + phosphorus_mg_kg + potassium_mg_kg <= 1000000)
);
CREATE TABLE IF NOT EXISTS scenarios (
    id INTEGER PRIMARY KEY,
    observation_id INTEGER NOT NULL REFERENCES observations(id),
    created_at TEXT NOT NULL,
    hypothetical INTEGER NOT NULL CHECK (hypothetical = 1),
    scenario_json TEXT NOT NULL CHECK (json_extract(scenario_json, '$.hypothetical') IS 1)
);
"""


@contextmanager
def connection(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            yield db
    finally:
        db.close()


def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with connection(path) as db:
        db.executescript(SCHEMA)


def now():
    return datetime.now(timezone.utc).isoformat()


def save_analysis(path, farm_id, observation_date, value_source, result, sample_record_id=None):
    """Use the inputs actually scored, never a later copy of the form fields."""
    if result.get("hypothetical") or "scenario" in result or "stress" not in result:
        raise ValueError("Expected an original integrated prediction")
    if not farm_id.strip() or not isinstance(observation_date, date):
        raise ValueError("Enter the farm and observation date")
    fields = {name: float(result["inputs"][name]) for name in FEATURES}
    fields.update(farm_id=farm_id.strip(), observation_date=observation_date.isoformat(),
                  value_source=value_source, sample_record_id=sample_record_id,
                  analysed_at=now(), dataset_version=result["dataset_version"],
                  model_version=result["model_version"],
                  analysis_json=json.dumps(result, allow_nan=False))
    # Column names above are fixed by the application. Values are bound separately.
    columns = ", ".join(fields)
    placeholders = ", ".join(":" + key for key in fields)
    with connection(path) as db:
        cursor = db.execute(f"INSERT INTO observations ({columns}) VALUES ({placeholders})", fields)
        return cursor.lastrowid


def recent(path, limit=5, farm_id=None):
    query = "SELECT * FROM observations"
    params = []
    if farm_id is not None:
        query += " WHERE farm_id = ?"
        params.append(farm_id)
    with connection(path) as db:
        rows = db.execute(query + " ORDER BY id DESC LIMIT ?", [*params, limit]).fetchall()
    records = []
    for row in rows:
        record = dict(row)
        record["analysis"] = json.loads(record.pop("analysis_json"))
        records.append(record)
    return records


def save_scenario(path, observation_id, comparison):
    """Link only an explicit what_if result from the same data and model versions."""
    scenario = comparison["scenario"]
    if scenario.get("hypothetical") is not True:
        raise ValueError("A scenario must be hypothetical")
    with connection(path) as db:
        row = db.execute("SELECT analysis_json FROM observations WHERE id = ?",
                         (observation_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown observation")
        original = json.loads(row["analysis_json"])
        if (any(original[key] != comparison[key] for key in ("inputs", "model_version", "dataset_version"))
                or any(
                    original["ppo_water"][k] != comparison["ppo_water"][k]
                    for k in ("initial_storage_mm", "effective_rainfall_mm"))):
            raise ValueError("Scenario inputs or model versions differ. Analyse the observation again.")
        cursor = db.execute(
            """INSERT INTO scenarios (observation_id, created_at, hypothetical, scenario_json)
               VALUES (?, ?, 1, ?)""",
            (observation_id, now(), json.dumps(scenario, allow_nan=False)))
        return cursor.lastrowid


def latest_scenario(path, observation_id):
    with connection(path) as db:
        row = db.execute("""SELECT scenario_json FROM scenarios WHERE observation_id = ?
                            AND json_extract(scenario_json, '$.stress') IS NOT NULL
                            ORDER BY id DESC LIMIT 1""",
                         (observation_id,)).fetchone()
    return json.loads(row["scenario_json"]) if row else None


def save_water(path, observation_id, settings, steps, control):
    payload = dict(hypothetical=True, kind="Water simulation", settings=settings,
                   steps=steps.to_dict("records"), control=control.to_dict("records"))
    with connection(path) as db:
        db.execute("""INSERT INTO scenarios (observation_id, created_at, hypothetical, scenario_json)
                      VALUES (?, ?, 1, ?)""",
                   (observation_id, now(), json.dumps(payload, allow_nan=False)))


def scenario_history(path):
    with connection(path) as db:
        return [dict(row) for row in db.execute("SELECT * FROM scenarios ORDER BY id DESC")]
