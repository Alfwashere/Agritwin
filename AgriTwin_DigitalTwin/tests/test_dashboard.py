"""Exercise the actual Streamlit script with isolated SQLite files."""
from datetime import date, timedelta
from io import BytesIO

import pandas as pd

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


def test_simulation_irrigation_history(app):
    from dashboard import history, water
    from digital_twin.nutrients import SOIL_FIELDS

    for page in ["History", "Digital Twin Simulation", "Irrigation Management"]:
        go(app, page)
        assert app.info and not app.metric
    go(app, "Farm Data Entry")
    click(app, "Load sample")
    click(app, "Analyse")
    row, = store.recent(config.DATABASE_PATH)
    trial = water.simulate(row, **dict(water.defaults(row), amount=10.), steps=4)
    for field in SOIL_FIELDS:
        assert trial[field].eq(row[field]).all()
    assert trial.residual.abs().max() < 1e-8
    table = water.policies(row)
    assert list(table.Policy) == ["PPO", "Rule-based", "No irrigation"]
    assert table["Water (mm)"].iloc[-1] == 0
    assert table.Reward.iloc[0] == pytest.approx(row["analysis"]["ppo_water"]["reward"])
    go(app, "Irrigation Management")
    assert app.warning and len(app.metric) == 3
    go(app, "Digital Twin Simulation")
    app.selectbox[0].select(10.0)
    click(app, "Run simulation")
    assert len(app.get("image")) == 1
    assert len(app.get("plotly_chart")) == 2
    click(app, "Save hypothetical water scenario")
    assert store.latest_scenario(config.DATABASE_PATH, row["id"]) is None
    go(app, "Crop-Stress Analysis")
    app.number_input[0].set_value(0.0)
    click(app, "Save hypothetical comparison")
    go(app, "History")
    assert len(app.get("download_button")) == 2
    assert not app.get("plotly_chart")
    saved = history.scenarios(config.DATABASE_PATH, history.measurements([row]))
    assert saved.status.tolist() == ["Hypothetical", "Hypothetical"]
    assert set(saved.kind) == {"Soil comparison", "Water simulation"}
    assert saved.iloc[0].nitrogen_mg_kg == 0
    assert saved.iloc[1].nitrogen_mg_kg == row["nitrogen_mg_kg"]
    exported = pd.read_csv(BytesIO(history.csv_bytes(saved)))
    assert exported.status.eq("Hypothetical").all()
    assert exported.observation_id.eq(row["id"]).all()
    entries = pd.read_csv(BytesIO(history.csv_bytes(history.measurements([row]))))
    assert "scenario_json" not in entries and len(entries) == 1
    day = date.fromisoformat(row["observation_date"])
    store.save_analysis(config.DATABASE_PATH, "Manual", day,
                        "Estimate", row["analysis"])
    app.run()
    app.selectbox[0].select("Manual").run()
    assert len(app.get("plotly_chart")) == 1
    assert len(app.get("download_button")) == 1
    app.date_input[0].set_value(day + timedelta(days=1)).run()
    assert app.warning and not app.dataframe
    app.date_input[1].set_value(day + timedelta(days=2)).run()
    assert app.info and not app.dataframe


def test_saved_performance_and_scope(app, tmp_path, monkeypatch):
    go(app, "Model Performance")
    assert app.subheader[0].value == "sample-data, simulation-based"
    app.selectbox[1].select("Nutrient sensitivity").run()
    assert not app.exception
    assert "outside_means" in app.selectbox[2].options
    assert "elevated_farm_sd" in app.selectbox[2].options
    assert [int(img.proto.imgs[0].caption[:2]) for img in app.get("image")] == list(range(18, 26))
    for section, count in [("Digital twin", 2), ("PPO and baselines", 6), ("SHAP", 3)]:
        app.selectbox[1].select(section).run()
        assert not app.exception and len(app.get("image")) == count
    monkeypatch.setattr(config, "ROOT", tmp_path)
    app.run()
    assert app.info and not app.dataframe
    folder = tmp_path / "results" / "real" / "reports" / "wrong_source"
    folder.mkdir(parents=True)
    source = next((config.RESULTS / "reports").glob("*/protocol.csv"))
    (folder / "protocol.csv").write_bytes(source.read_bytes())
    app.run()
    assert app.error and not app.dataframe
