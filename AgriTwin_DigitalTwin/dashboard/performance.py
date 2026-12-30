"""Browse one saved research report at a time without recomputing results."""
import pandas as pd
import streamlit as st

import config
from .common import heading


SECTIONS = {
    "Classification and confidence": (range(1, 7), ["classification", "classification_report",
        "confusion", "reliability", "roc", "class_distribution", "fold_settings", "predictions"]),
    "SHAP": (range(7, 10), ["shap_importance", "shap_values"]),
    "Digital twin": (range(10, 12), ["water_errors", "simulation_checks", "internal_replay",
                                      "water_scenarios", "water_steps"]),
    "PPO and baselines": (range(12, 18), ["policies", "training", "training_trends", "policy_episodes",
                                          "seed_means", "seed_sd", "episode_sd", "storage_trajectory"]),
    "Nutrient sensitivity": (range(18, 26), ["sweep_means", "sweep_farms", "sweep_farm_sd",
        "elevated_means", "elevated_farms", "elevated_farm_sd", "outside_means", "outside_farms",
        "outside_farm_sd", "range_groups", "grids", "paired_conditions", "sensitivity"]),
}


def read_table(file, scope):
    frame = pd.read_csv(file, keep_default_na=False)
    if "scope" not in frame or not frame.scope.eq(scope).all():
        raise ValueError("Report scope does not match its source directory.")
    return frame


def show(path):
    heading("SAVED RESEARCH REPORTS", "Model Performance")
    reports = {}
    for source in ("sample", "real"):
        root = config.output_dirs(source)[0] / "reports"
        for protocol in sorted(root.glob("*/protocol.csv"), reverse=True):
            reports[f"{source}-data · {protocol.parent.name}"] = (source, protocol.parent)
    if not reports:
        st.info("No reports found. Run python main.py results to generate one.")
        return
    source, folder = reports[st.selectbox("Report", list(reports))]
    scope = f"{source}-data, simulation-based"
    try:
        protocol = read_table(folder / "protocol.csv", scope)
        details = dict(zip(protocol["item"], protocol["detail"]))
        st.subheader(scope)
        st.caption(details.get("labels", "Label provenance unavailable"))
        st.write("Independent physical validation", details.get("physical validation", "not available"))
        st.caption("Policy run · " + details.get("policy run", "not available"))
        with st.expander("Report protocol"):
            st.dataframe(protocol, hide_index=True)
        topic = st.selectbox("Results section", list(SECTIONS))
        numbers, names = SECTIONS[topic]
        if topic == "Nutrient sensitivity":
            st.caption("Held-out model sensitivity only. Changes are percentage points or fractions "
                       "changing class. Elevated and out-of-range comparisons are separate.")
        available = [name for name in names if (folder / (name + ".csv")).is_file()]
        if available:
            name = st.selectbox("Table", available)
            frame = read_table(folder / (name + ".csv"), scope)
            st.dataframe(frame, hide_index=True)
        else:
            st.info("No tables available for this section.")
        st.subheader("Figures")
        for number in numbers:
            image = next(folder.glob(f"{number:02d}_*.png"), None)
            if image:
                st.image(str(image), caption=image.stem.replace("_", " "), width="stretch")
            else:
                st.caption(f"Figure {number} unavailable")
    except (ValueError, KeyError, OSError) as error:
        st.error(f"Cannot display this report. {error}")
