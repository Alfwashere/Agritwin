"""Manual entry. Only the explicit submit button invokes inference and writes to SQLite."""
from datetime import date
from math import isfinite

import streamlit as st

from database import store
from dataset import RANGES
from digital_twin.nutrients import NutrientState, SOIL_FIELDS
from digital_twin.soil_water_model import SoilWaterParams
from .common import LABELS, UNITS, heading

WATER = ("initial_storage_mm", "effective_rainfall_mm")


def populate(sample=None):
    state = st.session_state
    for key in (*LABELS, *WATER, "observation_date", "value_source", "sample_record_id"):
        state[key] = None
    state.farm_id = ""
    if sample:
        state.farm_id = str(sample["farm_id"])
        state.observation_date = date.fromisoformat(str(sample["observation_date"])[:10])
        state.value_source = "Estimate"
        state.sample_record_id = str(sample["record_id"])
        for key in LABELS:
            state[key] = float(sample[key])


def validate(state):
    missing = [label for key, label in LABELS.items() if state[key] is None]
    if not state.farm_id.strip():
        missing.append("Farm name or ID")
    if not state.observation_date:
        missing.append("Observation date")
    if not state.value_source:
        missing.append("Value source")
    if missing:
        raise ValueError("Complete the required fields: " + ", ".join(missing))
    for key, label in LABELS.items():
        low, high = RANGES[UNITS[key]]
        if not isfinite(state[key]) or not low <= state[key] <= high:
            bounds = f"{low:g} to {high:g}" if isfinite(high) else f"at least {low:g}"
            raise ValueError(f"{label} must be {bounds} {UNITS[key]}.")
    NutrientState.from_observation(state)
    rain = state.effective_rainfall_mm
    if rain is not None and not 0 <= rain <= state.rainfall_mm:
        raise ValueError("Effective rainfall must be between zero and total rainfall.")
    params = SoilWaterParams()
    if state.initial_storage_mm is not None and not params.s_min <= state.initial_storage_mm <= params.s_max:
        raise ValueError(f"Initial storage must be {params.s_min:g} to {params.s_max:g} mm.")


def inputs(fields):
    for column, key in zip(st.columns(len(fields)), fields):
        unit = "" if key == "soil_ph" else f" ({UNITS[key]})"
        column.number_input(LABELS[key] + unit, value=None, key=key, step=0.01, placeholder="Enter value")


def show(path):
    heading("MANUAL OBSERVATION", "Farm Data Entry")
    if "farm_id" not in st.session_state:
        st.session_state.sample_record_id = None
    st.caption("Enter one observation. Only Analyse saves it. Reset clears the form.")
    actions = st.container(horizontal=True)
    if actions.button("Load sample", icon=":material/upload_file:"):
        from integrated_predict import sample_observation
        try:
            populate(sample_observation())
        except (OSError, ValueError) as error:
            st.error(f"Unable to load the sample. {error}")
    if actions.button("Reset", icon=":material/restart_alt:"):
        populate()
    state = st.session_state
    if state.get("sample_record_id"):
        st.info(f"Started from sample {state.sample_record_id}. Soil values default to Estimate "
                "because the workbook does not identify a soil test.")

    with st.form("observation", enter_to_submit=False):
        farm, when = st.columns(2)
        farm.text_input("Farm name or ID", key="farm_id", placeholder="Enter a farm name or ID")
        when.date_input("Observation date", value=None, key="observation_date")
        st.subheader("Weather and moisture")
        inputs(("temperature_c", "relative_humidity_pct"))
        inputs(("rainfall_mm", "soil_moisture_pct"))
        st.subheader("Soil values")
        st.selectbox("Value source for N, P, K and pH", ["Soil test", "Estimate"],
                     index=None, key="value_source")
        inputs(SOIL_FIELDS[:2])
        inputs(SOIL_FIELDS[2:])
        st.caption("Enter soil concentrations in mg/kg and pH on the 0–14 scale.")
        with st.expander("Simulation settings · optional"):
            st.caption("Blank fields use midpoint storage and treat all rainfall as effective. "
                       "Starting storage is independent of measured soil moisture.")
            a, b = st.columns(2)
            a.number_input("Initial soil-water storage (mm)", key=WATER[0], value=None, step=0.1)
            b.number_input("Effective rainfall (mm)", key=WATER[1], value=None, step=0.1)
        submit = st.form_submit_button("Analyse", type="primary", icon=":material/analytics:")

    if submit:
        try:
            validate(state)
            with st.spinner("Calculating stress, SHAP contributions and the simulated water step…"):
                from integrated_predict import integrated_predict
                result = integrated_predict({key: state[key] for key in LABELS},
                                            **{key: state[key] for key in WATER})
            store.save_analysis(path, state.farm_id, state.observation_date, state.value_source,
                                result, state.get("sample_record_id"))
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"Analysis not saved. {error}")
            return
        state.next_page = "Crop-Stress Analysis"
        state.just_saved = True
        st.rerun()
