"""Shared display labels, units and navigation."""
from datetime import datetime

import streamlit as st

from dataset import CLASSIFIER, SCHEMA

LABELS = {
    "temperature_c": "Temperature", "relative_humidity_pct": "Relative humidity",
    "rainfall_mm": "Total rainfall", "soil_moisture_pct": "Soil moisture",
    "nitrogen_mg_kg": "Nitrogen (N)", "phosphorus_mg_kg": "Phosphorus (P)",
    "potassium_mg_kg": "Potassium (K)", "soil_ph": "Soil pH",
}
UNITS = SCHEMA[CLASSIFIER]
STYLE = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1210px; padding-top: 3.8rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .65rem .8rem; border-radius: .7rem; width: 100%;
}
[data-testid="stSidebar"] label:has(input:checked) {background: #ffffff20;}
[data-testid="stMetric"], [data-testid="stForm"], [data-testid="stPlotlyChart"] {
  background: white; border: 1px solid #dbe6da; border-radius: 16px;
  box-shadow: 0 4px 12px #21453305;
}
[data-testid="stMetric"] {padding: 1rem; min-height: 106px;}
[data-testid="stMetricValue"] {font-size: clamp(1.25rem, 2.1vw, 1.8rem); color: #184b3d;}
[data-testid="stMetricLabel"] {color: #50685d;}
[data-testid="stForm"] {padding: 1.3rem;}
.field-header {
  padding: 1.45rem 1.7rem; border-radius: 18px; background-color: #184b3d;
  background-image: repeating-radial-gradient(ellipse 52% 150% at 102% 155%,
      transparent 0 13px, #bcd9aa3d 14px 15px, transparent 16px 25px),
      linear-gradient(110deg,#133d32 38%,#285d47);
}
.field-header small {letter-spacing: .15em; font-weight: 650; color: #efdbac;}
.field-header h1 {
  padding: .35rem 0 0; margin: 0; line-height: 1.25; color: #fff;
  font-size: clamp(1.65rem,3vw,2.2rem);
}
@media (max-width: 640px) {
  .field-header {padding: 1.1rem;}
  [data-testid="stMetric"] {min-height: 0; padding: .65rem 1rem;}
}
</style>
"""


def heading(section, title):
    # Only page constants go into HTML. User input uses Streamlit text controls.
    st.html(f'<div class="field-header"><small>{section}</small><h1>{title}</h1></div>')


def navigate(page):
    st.session_state.next_page = page


def empty():
    st.info("No saved analyses yet. Enter a farm observation or load a sample to begin.")
    st.button("Enter farm data", type="primary", on_click=navigate, args=("Farm Data Entry",))


def context(row):
    st.text(f"{row['farm_id']}   ·   {row['observation_date']}   ·   Soil values: {row['value_source']}")
    stamp = datetime.fromisoformat(row["analysed_at"]).strftime("%d %b %Y, %H:%M UTC")
    source = f"Started from {row['sample_record_id']}" if row["sample_record_id"] else "Manual entry"
    st.caption(f"{source}  ·  Analysed {stamp}  ·  {row['analysis']['scope']}")


def warnings(result):
    fields = result["outside_training_range"]
    if fields:
        st.warning("Outside the model's training range: " + ", ".join(LABELS[k] for k in fields)
                   + ". Predictions may be less reliable. This range does not indicate soil sufficiency.")
    reference = result["nutrient_assessment"]["reference_warning"]
    if reference:
        for field, label in LABELS.items():
            reference = reference.replace(field, label)
        st.warning("Supplied reference range: " + reference)
    if result.get("original_moisture_warning"):
        st.warning(result["original_moisture_warning"])


def plot(fig, height, legend=False):
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_layout(height=height, margin=dict(l=48, r=22, t=40, b=36),
                      paper_bgcolor="white", plot_bgcolor="white", font_color="#294a3f",
                      showlegend=legend, xaxis_gridcolor="#e5ece4", yaxis_gridcolor="#e5ece4")
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
