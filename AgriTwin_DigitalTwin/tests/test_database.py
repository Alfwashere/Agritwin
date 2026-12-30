"""SQLite round trips use real sample-data, simulation-based results."""
from datetime import date, datetime, timezone
from hashlib import sha256
import sqlite3

import pytest

import config
from classifier import FEATURES
from database import store
from integrated_predict import integrated_predict, sample_observation, what_if


@pytest.fixture(scope="module")
def predictions():
    sample = sample_observation()
    result = integrated_predict(sample)
    comparison = what_if(sample, edits={"nitrogen_mg_kg": sample["nitrogen_mg_kg"] / 2},
                         irrigation_mm=0)
    return sample, result, comparison


@pytest.fixture
def path(tmp_path):
    db = tmp_path / "test.db"
    store.initialize(db)
    return db


def test_observations_persist_with_provenance(path, predictions):
    sample, result, _ = predictions
    assert not store.recent(path)
    observed = date.fromisoformat(str(sample["observation_date"])[:10])
    first = store.save_analysis(path, sample["farm_id"], observed, "Estimate", result, sample["record_id"])
    second = store.save_analysis(path, "O'Brien", observed, "Soil test", result)
    store.initialize(path)
    latest, earlier = store.recent(path)
    assert [latest["id"], earlier["id"]] == [second, first]
    assert earlier["sample_record_id"] == sample["record_id"]
    assert latest["sample_record_id"] is None and latest["value_source"] == "Soil test"
    assert earlier["observation_date"] == observed.isoformat()
    assert datetime.fromisoformat(earlier["analysed_at"]).tzinfo == timezone.utc
    assert earlier["analysis"] == result
    assert earlier["dataset_version"] == sha256(config.DATA_PATH.read_bytes()).hexdigest()
    assert len(earlier["model_version"]) == 64
    assert all(earlier[key] == sample[key] for key in FEATURES)
    with pytest.raises(sqlite3.IntegrityError):
        store.save_analysis(path, "O'Brien", observed, "Unknown", result)
    assert store.recent(path, farm_id="O'Brien") == [latest]


def test_hypothetical_isolation_and_constraints(path, predictions):
    sample, result, comparison = predictions
    observed = date.fromisoformat(str(sample["observation_date"])[:10])
    ident = store.save_analysis(path, sample["farm_id"], observed, "Estimate", result)
    before = store.recent(path)
    assert store.latest_scenario(path, ident) is None
    store.save_scenario(path, ident, comparison)
    assert store.latest_scenario(path, ident) == comparison["scenario"]
    with pytest.raises(ValueError, match="original"):
        store.save_analysis(path, sample["farm_id"], observed, "Estimate", comparison["scenario"])
    with pytest.raises(ValueError, match="hypothetical"):
        store.save_scenario(path, ident, dict(comparison, scenario=comparison["original"]))
    with pytest.raises(ValueError, match="versions"):
        store.save_scenario(path, ident, dict(comparison, model_version="different"))
    with store.connection(path) as db:
        for assignment in ("hypothetical = 0", "observation_id = -1", "scenario_json = '{}'"):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute("UPDATE scenarios SET " + assignment)
    assert store.recent(path) == before
