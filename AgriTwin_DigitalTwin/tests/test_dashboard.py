"""Exercise the actual Streamlit script with isolated SQLite files."""
from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

import config
from classifier import FEATURES
from database import store
from integrated_predict import sample_observation


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "dashboard.db")
    view = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=120).run()
    assert not view.exception
    return view


def click(view, label):
    next(button for button in view.button if button.label == label).click().run()
    assert not view.exception


def go(view, page):
    view.sidebar.radio[0].set_value(page).run()
    assert not view.exception


def test_empty_sample_reset_and_validation(app):
    assert app.info and not app.metric
    go(app, "Crop-Stress Analysis")
    assert app.info and not app.metric
    click(app, "Enter farm data")
    assert all(n.value is None for n in app.number_input)
    click(app, "Analyse")
    assert "required" in app.error[0].value
    click(app, "Load sample")
    sample = sample_observation()
    for key in FEATURES:
        assert app.number_input(key=key).value == sample[key]
    assert app.selectbox[0].value == "Estimate"
    app.number_input(key="soil_ph").set_value(15.0)
    click(app, "Analyse")
    assert "pH" in app.error[0].value
    app.number_input(key="soil_ph").set_value(float(sample["soil_ph"]))
    app.number_input(key="effective_rainfall_mm").set_value(float(sample["rainfall_mm"]) + 1)
    click(app, "Analyse")
    assert "Effective rainfall" in app.error[0].value
    click(app, "Reset")
    assert all(n.value is None for n in app.number_input)
    assert not app.text_input[0].value and not app.date_input[0].value
    assert app.selectbox[0].value is None
    assert not store.recent(config.DATABASE_PATH)


def test_sample_prediction_and_hypothetical(app):
    go(app, "Farm Data Entry")
    click(app, "Load sample")
    click(app, "Analyse")
    assert app.success and app.sidebar.radio[0].value == "Crop-Stress Analysis"
    original, = store.recent(config.DATABASE_PATH)
    stress = original["analysis"]["stress"]
    assert [m.value for m in app.metric] == [stress[name]["prediction"] for name in
        ("random_forest", "gradient_boosting", "soft_vote", "calibrated")]
    assert len(app.get("plotly_chart")) == 2
    assert original["sample_record_id"] == sample_observation()["record_id"]
    app.number_input[0].set_value(0.0)
    click(app, "Save hypothetical comparison")
    scenario = store.latest_scenario(config.DATABASE_PATH, original["id"])
    assert scenario["hypothetical"] and scenario["nutrient_assessment"]["values"]["nitrogen_mg_kg"] == 0
    go(app, "Overview")
    assert not app.warning
    assert any(m.value == f"{original['nitrogen_mg_kg']:g} mg/kg" for m in app.metric)
    assert store.recent(config.DATABASE_PATH) == [original]
    assert len(app.get("plotly_chart")) == 1


def test_manual_inputs_and_range_warning(app):
    go(app, "Farm Data Entry")
    sample = sample_observation()
    app.text_input[0].set_value(sample["farm_id"])
    app.date_input[0].set_value(date.fromisoformat(str(sample["observation_date"])[:10]))
    app.selectbox[0].set_value("Soil test")
    for key in FEATURES:
        app.number_input(key=key).set_value(float(sample[key]))
    app.number_input(key="nitrogen_mg_kg").set_value(0.0)
    click(app, "Analyse")
    go(app, "Overview")
    assert "Nitrogen" in app.warning[0].value
    row, = store.recent(config.DATABASE_PATH)
    assert row["sample_record_id"] is None and row["value_source"] == "Soil test"
    assert row["nitrogen_mg_kg"] == 0
