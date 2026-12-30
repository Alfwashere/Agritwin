"""Explain saved predictions and explicitly separate hypothetical comparisons."""
import plotly.graph_objects as go
import streamlit as st

from database import store
from digital_twin.nutrients import SOIL_FIELDS
from .common import LABELS, UNITS, context, empty, heading, plot, warnings


def probabilities(stress):
    labels = ["Low", "Moderate", "High"]
    fig = go.Figure()
    for key, name, color in (("soft_vote", "Raw soft vote", "#23634b"),
                             ("calibrated", "Calibrated", "#b57c42")):
        scores = stress[key]["probabilities"]
        fig.add_bar(name=name, x=labels, y=[scores[k] for k in labels], marker_color=color,
                    texttemplate="%{y:.1%}", textposition="outside",
                    hovertemplate="%{x} · %{y:.2%}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.14])
    fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom"))
    plot(fig, 330, legend=True)


def explanation(shap):
    if shap["base"] is None:
        st.info("No local explanation is available for this observation.")
        return
    contributions = shap["contributions"]
    keys = sorted(contributions, key=lambda k: abs(contributions[k]))
    st.subheader(f"What contributed to the {shap['class_name']} prediction?")
    st.write(f"The raw soft vote starts from a background probability of {shap['base']:.1%}. "
             "The bars show how each input raised or lowered it, in percentage points.")
    fig = go.Figure(go.Bar(y=[LABELS[k] for k in keys], x=[100 * contributions[k] for k in keys],
                           orientation="h", marker_color="#427963", texttemplate="%{x:+.2f}",
                           textposition="auto", hovertemplate="%{y} · %{x:+.3f} pp<extra></extra>"))
    fig.update_xaxes(title="SHAP contribution (percentage points)", zerolinecolor="#835f3d")
    plot(fig, 365)
    st.caption("SHAP explains the raw classifier for this observation. It cannot establish "
               "biological causes or explain the irrigation policy.")


def scenarios(path, row):
    result = row["analysis"]
    water = result["ppo_water"]
    with st.expander("Hypothetical soil comparison"):
        st.write("Edit soil values to compare stress with the saved observation. "
                 "Weather and measured moisture stay fixed. No irrigation is applied.")
        with st.form(f"compare_{row['id']}", enter_to_submit=False):
            edits = {}
            for i, field in enumerate(SOIL_FIELDS):
                if i % 2 == 0:
                    columns = st.columns(2)
                edits[field] = columns[i % 2].number_input(
                    f"Hypothetical {LABELS[field]} · {UNITS[field]}", value=row[field], step=0.01,
                    key=f"scenario_{row['id']}_{field}")
            submit = st.form_submit_button("Save hypothetical comparison")
        if submit:
            try:
                if all(value == row[k] for k, value in edits.items()):
                    raise ValueError("Change at least one soil value.")
                from integrated_predict import what_if
                comparison = what_if(result["inputs"], edits=edits, irrigation_mm=0,
                                     initial_storage_mm=water["initial_storage_mm"],
                                     effective_rainfall_mm=water["effective_rainfall_mm"])
                store.save_scenario(path, row["id"], comparison)
                st.success("Hypothetical comparison saved separately. The observation is unchanged.")
            except (ValueError, RuntimeError, OSError) as error:
                st.error(f"Comparison not saved. {error}")
                return
        scenario = store.latest_scenario(path, row["id"])
        if scenario:
            st.markdown("**Last hypothetical comparison · simulated inputs**")
            st.write(" · ".join(f"{LABELS[k]} {v:g} {UNITS[k]}"
                                for k, v in scenario["nutrient_assessment"]["values"].items()))
            warnings(scenario)
            if scenario["moisture_warning"]:
                st.warning(scenario["moisture_warning"])
            else:
                vote = scenario["stress"]["soft_vote"]
                st.write(f"Hypothetical soft vote: {vote['prediction']}")
                st.caption("Raw probability change from the saved observation")
                st.write(" · ".join(f"{c} {delta:+.2f} pp" for c, delta in vote["delta_pp"].items()))


def show(path):
    heading("MODEL EXPLANATION", "Crop-Stress Analysis")
    rows = store.recent(path, limit=1)
    if not rows:
        empty()
        return
    row = rows[0]
    if st.session_state.pop("just_saved", False):
        st.success("Analysis saved.")
    context(row)
    result = row["analysis"]
    warnings(result)
    stress = result["stress"]
    if result["ppo_water"]["moisture_warning"]:
        st.warning("Simulated irrigation scenario: " + result["ppo_water"]["moisture_warning"])
    for col, (key, label) in zip(st.columns(4), [
            ("random_forest", "Random Forest"), ("gradient_boosting", "Gradient Boosting"),
            ("soft_vote", "Soft-voting ensemble"), ("calibrated", "Calibrated ensemble")]):
        col.metric(label, stress.get(key, {}).get("prediction") or "Unavailable")
    if stress["soft_vote"]["prediction"]:
        st.subheader("Class probabilities")
        st.write(f"Raw confidence **{stress['soft_vote']['confidence_pct']:.2f}%**  ·  "
                 f"Calibrated confidence **{stress['calibrated']['confidence_pct']:.2f}%**")
        st.caption("Confidence is the largest class probability. It does not guarantee accuracy.")
        probabilities(stress)
        explanation(result["shap"])
    st.caption(result["interpretation"])
    scenarios(path, row)
    with st.expander("Saved versions"):
        st.text(f"Dataset SHA-256\n{row['dataset_version']}\nModel bundle SHA-256\n{row['model_version']}")
        st.text(result["ppo"]["model"])
