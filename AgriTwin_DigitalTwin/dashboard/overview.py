"""Latest saved observation and recent entries. Never read scenario rows here."""
import plotly.graph_objects as go
import streamlit as st

from database import store
from digital_twin.nutrients import SOIL_FIELDS
from .common import LABELS, UNITS, context, empty, heading, navigate, plot, warnings


def show(path):
    heading("FARM SNAPSHOT", "Overview")
    rows = store.recent(path)
    if not rows:
        empty()
        return
    row = rows[0]
    context(row)
    result = row["analysis"]
    vote = result["stress"]["soft_vote"]
    water = result["ppo_water"]
    cols = st.columns(3)
    cols[0].metric("Crop stress · soft vote", vote["prediction"] or "Unavailable")
    confidence = vote["confidence_pct"]
    cols[1].metric("Raw confidence", f"{confidence:.1f}%" if confidence is not None else "Unavailable")
    cols[2].metric("Simulated irrigation", f"{water['irrigation_mm']:g} mm")
    st.caption(result["ppo"]["warning"])
    st.button("View crop-stress analysis", on_click=navigate, args=("Crop-Stress Analysis",))

    st.subheader("Observation")
    for fields in (("temperature_c", "relative_humidity_pct", "rainfall_mm", "soil_moisture_pct"),
                   SOIL_FIELDS):
        for col, field in zip(st.columns(4), fields):
            col.metric(LABELS[field], f"{row[field]:g} {UNITS[field]}")
    st.caption("Soil values are shown as entered. Training ranges describe the sample only.")
    warnings(result)

    st.subheader("Soil-water storage")
    st.caption("One simulated step under the saved PPO action. Both depths are model states.")
    fig = go.Figure(go.Bar(x=["Initial storage", "Next storage"],
                           y=[water["initial_storage_mm"], water["next_storage_mm"]],
                           marker_color=["#94ae87", "#22634c"], texttemplate="%{y:.2f} mm",
                           textposition="auto", hovertemplate="%{y:.2f} mm<extra></extra>"))
    fig.update_yaxes(title="Storage (mm)", rangemode="tozero")
    plot(fig, 240)
    st.subheader("Recent farm observations")
    st.dataframe([{"Farm": r["farm_id"], "Observation date": r["observation_date"],
                   "Soil source": r["value_source"], "Moisture (%)": r["soil_moisture_pct"],
                   "Stress": r["analysis"]["stress"]["soft_vote"]["prediction"]} for r in rows],
                 hide_index=True)
