"""Numbered research figures from the same tables as the workbook."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import config
from classifier import FEATURES
from digital_twin.nutrients import SOIL_FIELDS
from digital_twin.soil_water_model import ACTION_MM
from ppo.irrigation import LOW, HIGH
from .metrics import CLASSES

COLORS = ["#126859", "#3659a1", "#cb5b25", "#795695", "#ad8024", "#477582"]
MODELS = {"random_forest": "RF", "gradient_boosting": "GB",
          "soft_voting": "RF–GB", "calibrated": "Calibrated"}
NAMES = ["N", "P", "K", "pH"]


def render(out, t, scope, run):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.prop_cycle": matplotlib.cycler(color=COLORS), "axes.axisbelow": True})
    def save(number, filename, title):
        fig = plt.gcf()
        note = scope
        if 12 <= number <= 17:
            note += "  |  " + run.split("_")[0] + " PPO run"
        if number >= 18:
            note += "  |  held-out model sensitivity"
        # Reserve a little more vertical space above panels with their own titles.
        top = 1.12 if number in (4, 5, 24, 25) else 1.04
        fig.suptitle(title + "\n" + note, fontsize=12, y=top)
        fig.savefig(out / f"{number:02d}_{filename}.png", dpi=320, bbox_inches="tight",
                    facecolor="white", pad_inches=0.18)
        plt.close(fig)

    def axes(width=7.2, height=4):
        _, ax = plt.subplots(figsize=(width, height))
        ax.grid(axis="y", color="#dce4e5", linewidth=.65)
        return ax

    def bars(data, unit, angle=0):
        ax = axes()
        data.plot.bar(ax=ax, rot=angle, width=.78, color=COLORS)
        ax.set(xlabel="", ylabel=unit)
        return ax

    bars(t["class_distribution"].set_index("label").records.sort_index(), "Records")
    save(1, "classes", "Stress labels in the classifier sheet")
    scores = t["classification"].query("farm == 'all'").set_index("model").rename(index=MODELS)
    bars(scores.accuracy, "Accuracy").set_ylim(0, 1)
    save(2, "accuracy", "Held-out accuracy")
    macro = t["classification_report"].query("farm == 'all' and label == 'macro avg'")
    ax = bars(macro.set_index("model").rename(index=MODELS)[["precision", "recall", "f1-score"]],
              "Macro average")
    ax.set_ylim(0, 1.18)
    ax.legend(ncol=3, loc="upper center")
    save(3, "scores", "Held-out classification scores")

    fig, panels = plt.subplots(2, 2, figsize=(7.6, 6.8), layout="constrained")
    matrices = t["confusion"].query("farm == 'all'")
    for ax, (model, name) in zip(panels.flat, MODELS.items()):
        counts = matrices[matrices.model == model][CLASSES].to_numpy()
        peak = matrices[CLASSES].to_numpy().max()
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=peak)
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set(title=name, xlabel="Predicted", ylabel="Recorded")
        for (i, j), n in np.ndenumerate(counts):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if n > peak/2 else "black")
    save(4, "confusion", "Held-out confusion matrices")
    fig, panels = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, label in zip(panels, CLASSES):
        if label not in set(t["roc"].label):
            ax.set_title(label)
            ax.text(.5, .5, "not available", ha="center")
            continue
        for model, d in t["roc"].groupby("model"):
            line = d[d.label == label]
            ax.plot(line.fpr, line.tpr, label=MODELS[model])
        ax.plot([0, 1], [0, 1], "k:", lw=.7)
        ax.set(title=label, xlabel="False positive rate")
    panels[0].set_ylabel("True positive rate")
    if panels[-1].lines:
        panels[-1].legend(fontsize=8)
    save(5, "roc", "One-vs-rest ROC on held-out farms")
    ax = axes()
    ax.plot([0, 1], [0, 1], "k:", label="Ideal")
    for model, d in t["reliability"].query("farm == 'all'").groupby("model"):
        ax.plot(d.confidence, d.accuracy, "o-", label=MODELS[model])
    ax.set(xlabel="Mean top-class probability", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend()
    save(6, "reliability", "Reliability by occupied confidence bin")

    # One named raw output throughout, with fold-specific training backgrounds.
    local = t["shap_values"].query("label == 'High'").set_index("record_id")
    observed = t["sensitivity"].query("kind == 'original'").set_index("record_id").loc[local.index]
    values = shap.Explanation(values=local[FEATURES].to_numpy(), base_values=local.base.to_numpy(),
                              data=observed[FEATURES].to_numpy(), feature_names=FEATURES)
    np.random.seed(config.SENSITIVITY_SEED)
    shap.plots.beeswarm(values, show=False)
    save(7, "shap_summary", "Raw High probability · held-out SHAP contributions")
    shap.plots.bar(values, show=False)
    save(8, "importance", "Raw High probability · mean absolute contribution")
    shap.plots.waterfall(values[0], show=False)
    save(9, "waterfall", f"Raw High probability · {local.index[0]}")

    df = t["internal_replay"]
    ax = axes(8)
    ax.plot(df.soil_water_storage_next_mm, label="Workbook", lw=2)
    ax.plot(df.sim_next, "--", label="Replay", lw=1.3)
    ax.set(xlabel="Transition index", ylabel="Next storage (mm)")
    ax.legend()
    save(10, "replay", "Internal replay consistency · no field validation")
    physical = t["water_steps"].query("mode == 'physical' and scenario == 'normal'")
    ax = axes(8)
    physical.set_index("step")[["rain", "effective_irrigation", "actual_et", "drainage", "overflow"]].rename(
        columns={"effective_irrigation": "effective irrigation", "actual_et": "actual ET"}).plot(ax=ax)
    ax.set_ylabel("Depth per step (mm)")
    save(11, "balance", "Water-balance components · normal scenario")
    ax = axes()
    for seed, d in t["training"].groupby("seed"):
        ax.plot(d.timestep, d.rolling_mean_50, "o-", ms=3, label=f"Seed {seed}")
    ax.set(xlabel="Training steps", ylabel="Episode return · trailing up to 50 episodes")
    ax.legend()
    save(12, "training", "PPO learning curves · convergence unverified")
    policies = t["policies"]
    overall = policies.query("scenario == 'all'").set_index("policy")
    sd = t["episode_sd"].query("scenario == 'all'").set_index("policy").loc[overall.index]
    for number, field, title, unit in [
            (13, "reward", "Paired policy returns", "Episode return"),
            (14, "irrigation", "Applied irrigation by policy", "Irrigation (mm per episode)")]:
        ax = axes()
        overall[field].plot.bar(ax=ax, rot=25, yerr=sd[field], capsize=4, color=COLORS)
        ax.set(xlabel="", ylabel=unit)
        save(number, field, title + " · mean ± episode SD")
    action = overall.filter(regex="^action_").copy()
    action.columns = [f"{mm:g} mm" for mm in ACTION_MM]
    ax = axes()
    action.plot.bar(stacked=True, ax=ax, color=COLORS, rot=25)
    ax.set(xlabel="", ylabel="Share of steps (%)", ylim=(0, 120))
    ax.legend(ncol=4, loc="upper center")
    save(15, "actions", "Irrigation action distribution")
    ax = axes(8)
    ax.axhspan(LOW, HIGH, color="#d3ede4")
    t["storage_trajectory"].pivot(index="t", columns="policy", values="storage_next").plot(ax=ax)
    ax.set(xlabel="Step index", ylabel="Mean next storage (mm)")
    ax.legend(bbox_to_anchor=(1, 1))
    save(16, "storage", "Storage over time · shaded assumed band")
    weather = policies.query("scenario != 'all'").pivot(index="scenario", columns="policy", values="reward")
    bars(weather, "Mean episode return", 20).legend(bbox_to_anchor=(1, 1))
    save(17, "weather", "Policy performance by weather regime")
    sensitivity_figures(t, axes, bars, save)


def sensitivity_figures(t, axes, bars, save):
    means = t["sweep_means"]
    for number, (field, name) in enumerate(zip(SOIL_FIELDS, NAMES), start=18):
        d = means[means.kind == field].set_index("level")
        levels = [f"q{q:g}" for q in config.SWEEP_QUANTILES]
        ax = axes()
        ax.axhline(0, color="grey", lw=.7)
        for label, color in zip(CLASSES, COLORS):
            for key, style in (("raw", "o-"), ("cal", "s--")):
                ax.plot(np.array(config.SWEEP_QUANTILES)*100, d.loc[levels, f"{key}_{label}_pp"],
                        style, color=color, label=f"{label} · {key}", ms=4)
        ax.set(xlabel="Training-fold percentile", ylabel="Mean probability change (pp)")
        ax.set_xticks(np.array(config.SWEEP_QUANTILES) * 100)
        ax.legend(bbox_to_anchor=(1, 1))
        save(number, field, f"{name} sensitivity · change from original (n = {int(d.scored.iloc[0])})")

    d = t["sensitivity"]
    after = d.query("level == 'nutrients' and range_group == 'within'")
    before = d.query("kind == 'original'").set_index("record_id").loc[after.record_id]
    changes = pd.DataFrame({"Original": before[list(SOIL_FIELDS)].mean(),
                            "Modified": after[list(SOIL_FIELDS)].mean()})
    changes.index = NAMES
    bars(changes.iloc[:3], "Mean concentration (mg/kg)")
    save(22, "inputs", f"Original and modified NPK · training P{config.NPK_QUANTILE*100:g} (n = {len(after)})")
    paired = means.query("kind == 'paired'").set_index("level").loc[
        ["irrigation", "nutrients", "combined"]]
    paired.index = ["Irrigation only", "Nutrients only", "Combined"]
    bars(100 * paired[["raw_changed", "cal_changed"]].rename(
        columns={"raw_changed":"Raw", "cal_changed":"Calibrated"}), "Class changes (%)")
    save(23, "paired", f"Paired scenarios · share changing predicted class (n = {len(after)})")

    # Mark extrapolation separately on both probability panels.
    elevated = t["elevated_means"].copy()
    elevated.index = ["Elevated NPK*"]
    scenarios = pd.concat([paired, elevated])
    fig, panels = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, key in zip(panels, ("raw", "cal")):
        values = scenarios[[f"{key}_{label}_pp" for label in CLASSES]].copy()
        values.columns = CLASSES
        values.plot.bar(ax=ax, color=COLORS, rot=25, legend=False)
        ax.set(title="Raw" if key == "raw" else "Calibrated", xlabel="")
        ax.axhline(0, color="grey", lw=.7)
        ax.axvline(2.5, color="grey", ls=":")
    panels[0].set_ylabel("Mean probability change (pp)")
    panels[-1].legend(bbox_to_anchor=(1, 1))
    save(24, "probability_changes", "Probability changes from original · *separate extrapolation")
    fig, panels = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    for ax, label in zip(panels, CLASSES):
        values = paired[[f"shap_{k}_{label}_pp" for k in SOIL_FIELDS]].copy()
        values.columns = NAMES
        values.plot.bar(ax=ax, color=COLORS, rot=28, legend=False)
        ax.set(title=label, xlabel="")
        ax.axhline(0, color="grey", lw=.7)
    panels[0].set_ylabel("Mean change in contribution (pp)")
    panels[-1].legend(bbox_to_anchor=(1, 1))
    save(25, "soil_shap", "Soil SHAP contributions to raw class probabilities · paired changes")
