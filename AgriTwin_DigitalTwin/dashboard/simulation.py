"""Manual what-if experiment with a no-irrigation control."""
import plotly.graph_objects as go
import streamlit as st

from database import store
from digital_twin.nutrients import SOIL_FIELDS
from digital_twin.soil_water_model import ACTION_MM, SoilWaterParams
from .common import LABELS, UNITS, context, empty, heading, plot
from .water import defaults, simulate


def farm(step):
    """Schematic soil profile. The blue area represents the fraction of storage capacity."""
    params = SoilWaterParams()
    height = 95 * (step.storage_next - params.s_min) / (params.s_max - params.s_min)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 230"
             font-family="sans-serif" role="img" aria-label="Simulated farm water storage">
      <rect width="700" height="230" rx="18" fill="#e1eee9"/>
      <circle cx="635" cy="48" r="25" fill="#e6bc69"/>
      <path d="M0 98 Q170 20 360 102 Q520 30 700 94 V120 H0Z" fill="#a6c096"/>
      <rect y="115" width="700" height="115" rx="12" fill="#956c4d"/>
      <rect x="10" y="{220-height}" width="680" height="{height}" rx="6" fill="#397c93"/>
      <path d="M0 115H700" stroke="#416748" stroke-width="9"/>
      <defs><g id="plant" fill="#23634b"><path d="M0 110V78" stroke="#23634b" stroke-width="4"/>
        <path d="M0 95Q-26 95 -26 74Q-4 74 0 95M0 88Q24 86 26 64Q0 66 0 88"/></g></defs>
      {''.join(f'<use href="#plant" x="{x}"/>' for x in range(60,690,83))}
      <g font-size="18" fill="#153b33" font-weight="600">
        <text x="22" y="38">Rain {step.rain:g} mm</text>
        <text x="190" y="38">Irrigation {step.irrigation:g} mm</text>
        <text x="400" y="38">ET {step.actual_et:.2f} mm</text>
        <text x="350" y="180" text-anchor="middle" fill="white">Storage {step.storage_next:.2f} mm</text>
      </g>
    </svg>"""
    st.image(svg, width="stretch")


def show(path):
    heading("WATER BALANCE", "Digital Twin Simulation")
    rows = store.recent(path, limit=1)
    if not rows:
        empty()
        return
    row = rows[0]
    context(row)
    st.caption("Hypothetical simulation. Each step repeats the entered weather and irrigation. "
               "The control uses identical conditions with no irrigation.")
    d = defaults(row)
    p = SoilWaterParams()
    with st.form(f"simulation_{row['id']}"):
        a, b, c = st.columns(3)
        temperature = a.number_input("Temperature (°C)", -90., 60., float(d["temperature"]))
        humidity = b.number_input("Relative humidity (%)", 0., 100., float(d["humidity"]))
        rain = c.number_input("Effective rain (mm/step)", min_value=0., value=float(d["rain"]))
        storage = a.number_input("Initial storage (mm)", p.s_min, p.s_max, float(d["storage"]))
        amount = b.selectbox("Irrigation (mm/step)", ACTION_MM, index=ACTION_MM.index(d["amount"]))
        steps = c.number_input("Duration (steps)", 1, 365, 7)
        run = st.form_submit_button("Run simulation", type="primary")

    st.subheader("Virtual soil")
    for col, field in zip(st.columns(4), SOIL_FIELDS):
        col.metric(LABELS[field], f"{row[field]:g} {UNITS[field]}")
    st.caption("N, P, K and pH stay constant throughout both runs. Only water storage changes.")
    key = f"run_{row['id']}"
    if run:
        settings = dict(temperature=temperature, humidity=humidity, rain=rain,
                        storage=storage, amount=amount, steps=steps)
        st.session_state[key] = (settings, simulate(row, **settings),
                                 simulate(row, **dict(settings, amount=0.0)))
    if key not in st.session_state:
        st.info("Run the simulation to view the farm and compare water balances.")
        return
    settings, trial, dry = st.session_state[key]
    st.subheader("Last simulation")
    st.caption(f"{settings['steps']} steps at {settings['temperature']:g} °C and "
               f"{settings['humidity']:g}% humidity. Blue shows storage relative to capacity.")
    step = st.slider("Inspect step", 1, len(trial), len(trial)) if len(trial) > 1 else 1
    state = trial.iloc[step-1]
    farm(state)
    a, b, c, d = st.columns(4)
    a.metric("Starting storage", f"{state.storage_start:.2f} mm")
    b.metric("Simulated moisture", f"{state.moisture_pct:.2f}%")
    c.metric("Drainage", f"{state.drainage:.2f} mm")
    d.metric("Overflow", f"{state.overflow:.2f} mm")
    st.subheader("Storage comparison")
    fig = go.Figure()
    for frame, name, color, dash in [(trial, "Scenario", "#23634b", "solid"),
                                     (dry, "No irrigation", "#aa6b37", "dash")]:
        fig.add_scatter(x=list(range(len(frame)+1)), y=[settings["storage"], *frame.storage_next],
                        name=name, line=dict(color=color, dash=dash), mode="lines+markers")
    fig.update_layout(xaxis_title="Step", yaxis_title="Storage (mm)", legend_orientation="h")
    plot(fig, 320, legend=True)
    st.write(f"Final storage difference {trial.storage_next.iloc[-1]-dry.storage_next.iloc[-1]:+.2f} mm "
             f" · Total irrigation {trial.irrigation.sum():g} mm")
    st.subheader("Water per step")
    fig = go.Figure()
    for field, label, color in [("rain","Rain","#548ba3"), ("irrigation","Irrigation","#23634b"),
                                ("actual_et","ET","#bc884c"), ("drainage","Drainage","#93634b"),
                                ("overflow","Overflow","#879a68")]:
        fig.add_bar(x=trial.step, y=trial[field], name=label, marker_color=color)
    fig.update_layout(xaxis_title="Step", yaxis_title="Depth (mm)", legend_orientation="h")
    plot(fig, 330, legend=True)
    if st.button("Save hypothetical water scenario"):
        store.save_water(path, row["id"], settings, trial, dry)
        st.success("Saved under hypothetical scenarios in History.")
