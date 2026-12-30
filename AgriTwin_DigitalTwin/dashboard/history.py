"""Observation filters and exports. Scenarios never enter the trend data."""
import json
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database import store
from digital_twin.nutrients import SOIL_FIELDS
from .common import LABELS, UNITS, empty, heading, plot


def measurements(rows):
    records = []
    for row in rows:
        record = row.copy()
        result = record.pop("analysis")
        vote = result["stress"]["soft_vote"]
        records.append(dict(**record, scope=result["scope"], stress=vote["prediction"],
                            confidence_pct=vote["confidence_pct"],
                            simulated_irrigation_mm=result["ppo"]["irrigation_mm"],
                            simulated_storage_mm=result["ppo_water"]["next_storage_mm"]))
    return pd.DataFrame(records)


def scenarios(path, selected):
    parents = selected.set_index("id")
    records = []
    for item in store.scenario_history(path):
        parent = item["observation_id"]
        if parent not in parents.index:
            continue
        data = json.loads(item["scenario_json"])
        row = parents.loc[parent]
        record = dict(scenario_id=item["id"], observation_id=parent, status="Hypothetical",
                      farm_id=row.farm_id, observation_date=row.observation_date,
                      saved_at=item["created_at"], kind=data.get("kind", "Soil comparison"),
                      scope=row.scope, model_version=row.model_version, dataset_version=row.dataset_version)
        if "settings" in data:
            settings = data["settings"]
            record.update(temperature_c=settings["temperature"], humidity_pct=settings["humidity"],
                          effective_rain_mm_per_step=settings["rain"], initial_storage_mm=settings["storage"],
                          irrigation_mm_per_step=settings["amount"], steps=settings["steps"])
            record.update({field: data["steps"][0][field] for field in SOIL_FIELDS})
            record["final_storage_mm"] = data["steps"][-1]["storage_next"]
            record["control_storage_mm"] = data["control"][-1]["storage_next"]
        else:
            record.update(data["nutrient_assessment"]["values"])
            record["stress"] = data["stress"]["soft_vote"]["prediction"]
            record["irrigation_mm"] = data["irrigation_mm"]
        records.append(dict(**record, scenario_json=item["scenario_json"]))
    return pd.DataFrame(records)


def csv_bytes(frame):
    data = frame.copy()
    # Keep user-entered farm names as text when a CSV is opened in a spreadsheet.
    data["farm_id"] = data.farm_id.map(lambda s: "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s)
    return data.to_csv(index=False).encode("utf-8-sig")


def download(frame, name):
    st.download_button("Export " + name.replace("_", " ") + " CSV",
                       csv_bytes(frame), name + ".csv", "text/csv")


def show(path):
    heading("LOCAL RECORDS", "History")
    rows = store.recent(path, limit=-1)
    if not rows:
        empty()
        return
    frame = measurements(rows)
    a, b, c = st.columns(3)
    farm = a.selectbox("Farm", sorted(frame.farm_id.unique()), index=None, placeholder="All farms")
    start = b.date_input("From", date.fromisoformat(frame.observation_date.min()))
    end = c.date_input("Through", date.fromisoformat(frame.observation_date.max()))
    if not start or not end or start > end:
        st.warning("Choose a valid observation date range.")
        return
    selected = frame[frame.observation_date.between(start.isoformat(), end.isoformat())]
    if farm is not None:
        selected = selected[selected.farm_id == farm]
    if selected.empty:
        st.info("No observations match these filters.")
        return
    st.subheader("Observations")
    st.caption("Both lists use the original observation date. Predictions and water results are simulations.")
    st.dataframe(selected, hide_index=True)
    download(selected, "observations")
    st.subheader("Manual entry trends")
    st.caption("Only manually entered observations, including estimates. Excludes workbook examples "
               "and all hypothetical scenarios.")
    manual = selected[selected.sample_record_id.isna()].sort_values(["observation_date", "id"])
    if manual.empty:
        st.info("No manual entries in this selection.")
    else:
        field = st.selectbox("Trend", [*SOIL_FIELDS, "soil_moisture_pct", "temperature_c",
                                       "relative_humidity_pct", "rainfall_mm"],
                             format_func=LABELS.get)
        fig = go.Figure()
        for name, data in manual.groupby("farm_id"):
            fig.add_scatter(x=data.observation_date, y=data[field], name=name, mode="lines+markers",
                            text=data.value_source, hovertemplate="%{x} · %{y} · %{text}")
        fig.update_layout(yaxis_title=f"{LABELS[field]} ({UNITS[field]})", xaxis_type="date",
                          legend_orientation="h", colorway=["#23634b", "#ab7542", "#568b9a"])
        plot(fig, 315, legend=True)
    st.subheader("Hypothetical scenarios")
    saved = scenarios(path, selected)
    if saved.empty:
        st.info("No saved scenarios for these observations.")
    else:
        st.dataframe(saved.drop(columns="scenario_json"), hide_index=True)
        download(saved, "hypothetical_scenarios")
