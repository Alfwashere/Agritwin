"""One-step policy comparison on a shared observation."""
import plotly.graph_objects as go
import streamlit as st

from database import store
from .common import context, empty, heading, plot
from .water import policies


def show(path):
    heading("PAIRED WATER DECISIONS", "Irrigation Management")
    st.warning("Simulation only. Unvalidated for real farms. No irrigation equipment is controlled.")
    rows = store.recent(path, limit=1)
    if not rows:
        empty()
        return
    row = rows[0]
    context(row)
    result = row["analysis"]
    st.caption(result["ppo"]["warning"])
    try:
        table = policies(row)
    except ValueError as error:
        st.error(str(error))
        return
    water = result["ppo_water"]
    a, b, c = st.columns(3)
    a.metric(f"PPO action {result['ppo']['action']}", f"{water['irrigation_mm']:g} mm")
    b.metric("Next storage", f"{water['next_storage_mm']:.2f} mm")
    c.metric("Simulated reward", f"{water['reward']:.3f}")
    st.subheader("Water use per step")
    st.caption(f"All three start at {water['initial_storage_mm']:g} mm with the same weather "
               f"and {water['effective_rainfall_mm']:g} mm effective rain. PPO uses the saved action.")
    if table["Water (mm)"].eq(0).all():
        st.info("All three policies chose no irrigation for this step.")
    else:
        fig = go.Figure(go.Bar(x=table.Policy, y=table["Water (mm)"], texttemplate="%{y:g} mm",
                               marker_color=["#23634b", "#ad7946", "#90ae87"]))
        fig.update_yaxes(title="Irrigation (mm)", rangemode="tozero")
        plot(fig, 260)
    st.dataframe(table, hide_index=True)
    st.caption("Reward uses the training objective. A higher value indicates a better score "
               "under its assumed water balance and penalties.")
