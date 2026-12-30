"""Run from AgriTwin_DigitalTwin with python -m streamlit run app.py."""
import sqlite3

import streamlit as st

import config
from dashboard import entry, history, irrigation, overview, performance, simulation, stress
from dashboard.common import STYLE
from database import store


def main():
    st.set_page_config(page_title="AgriTwin++", page_icon="🌱", layout="wide")
    st.html(STYLE)
    pages = {"Overview": overview.show, "Farm Data Entry": entry.show,
             "Crop-Stress Analysis": stress.show,
             "Digital Twin Simulation": simulation.show,
             "Irrigation Management": irrigation.show,
             "History": history.show, "Model Performance": performance.show}
    if "next_page" in st.session_state:
        st.session_state.page = st.session_state.pop("next_page")
    with st.sidebar:
        st.markdown("## :material/eco: AgriTwin++")
        st.caption("FARM OBSERVATIONS")
        st.divider()
        page = st.radio("Workspace", list(pages), key="page", label_visibility="collapsed")
        st.divider()
        st.markdown("**Saved report scope**" if page == "Model Performance"
                    else "**Sample-data, simulation-based**")
        st.write("Manual observations only. Irrigation results are unvalidated simulations.")

    try:
        store.initialize(config.DATABASE_PATH)
        pages[page](config.DATABASE_PATH)
    except (sqlite3.Error, OSError) as error:
        st.error(f"Unable to access the local data. {error}")


if __name__ == "__main__":
    main()
