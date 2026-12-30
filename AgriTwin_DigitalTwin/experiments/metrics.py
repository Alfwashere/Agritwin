"""Report tables. All class metrics use held-out predictions."""
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             log_loss, roc_auc_score, roc_curve)

import config
from dataset import LABELS, load_rl_data
from classifier import FEATURES
from digital_twin.scenarios import SCENARIOS, compare, summarize
from digital_twin.soil_water_model import SoilWaterParams, evapotranspiration, transition
from digital_twin.whatif import paired_moisture
from .validation import replay, scenario_tests

CLASSES = sorted(LABELS["crop_stress_label"])
NA = "not available"


def classification(tables):
    scores, reports, matrices, bins, curves = [], [], [], [], []
    for model, data in tables["predictions"].groupby("model"):
        for farm, group in [("all", data), *data.groupby("farm")]:
            y, pred = group.actual, group.predicted
            probs = group[CLASSES].to_numpy()
            truth = y.to_numpy()[:, None] == np.array(CLASSES)
            report = classification_report(y, pred, labels=CLASSES, output_dict=True, zero_division=0)
            keys = dict(model=model, farm=farm)
            for name in [*CLASSES, "macro avg", "weighted avg"]:
                reports.append(dict(**keys, label=name, **report[name]))
            matrix = confusion_matrix(y, pred, labels=CLASSES)
            for label, counts in zip(CLASSES, matrix):
                matrices.append(dict(**keys, actual=label, **dict(zip(CLASSES, counts))))
            confidence = probs.max(axis=1)
            correct = (y == pred).to_numpy()
            index = np.minimum((confidence * config.RELIABILITY_BINS).astype(int),
                               config.RELIABILITY_BINS - 1)
            ece = 0
            for b in np.unique(index):
                mask = index == b
                conf, acc = confidence[mask].mean(), correct[mask].mean()
                ece += mask.mean() * abs(conf - acc)
                bins.append(dict(**keys, bin=b, count=mask.sum(), confidence=conf, accuracy=acc))
            auc = np.nan
            if y.nunique() == len(CLASSES):
                auc = roc_auc_score(y, probs, labels=CLASSES, multi_class="ovr", average="macro")
            scores.append(dict(**keys, n=len(y), accuracy=accuracy_score(y, pred),
                               macro_f1=report["macro avg"]["f1-score"],
                               weighted_f1=report["weighted avg"]["f1-score"],
                               macro_auc_ovr=auc, brier=((probs-truth)**2).sum(axis=1).mean(),
                               ece=ece, log_loss=log_loss(y, probs, labels=CLASSES)))
            if farm == "all":
                for i, label in enumerate(CLASSES):
                    if truth[:, i].any() and not truth[:, i].all():
                        fpr, tpr, _ = roc_curve(truth[:, i], probs[:, i])
                        curves.append(pd.DataFrame(dict(model=model, label=label, fpr=fpr, tpr=tpr)))
    distribution = tables["predictions"].query("model == 'soft_voting'").actual.value_counts()
    tables.update(class_distribution=distribution.rename_axis("label").reset_index(name="records"),
                  classification=pd.DataFrame(scores), classification_report=pd.DataFrame(reports),
                  confusion=pd.DataFrame(matrices), reliability=pd.DataFrame(bins),
                  roc=pd.concat(curves, ignore_index=True) if curves else
                  pd.DataFrame(columns=["model", "label", "fpr", "tpr"]))


def paired_conditions(rows, seed):
    """Audit paired inputs against a repeat of the deterministic one-step simulation."""
    original = rows[rows.kind == "original"].set_index("record_id")
    weather = ["temperature_c", "relative_humidity_pct", "rainfall_mm"]
    conditions = original[["farm", *weather, "measured_moisture_pct"]].copy()
    params = SoilWaterParams()
    start = (params.s_min + params.s_max) / 2
    amount = config.SENSITIVITY_IRRIGATION_MM
    conditions["initial_storage_mm"] = start
    conditions["effective_rainfall_mm"] = conditions.rainfall_mm
    conditions["irrigation_mm"] = amount
    conditions["model_seed"] = seed
    conditions["shap_seed"] = config.SENSITIVITY_SEED
    pairs = [paired_moisture(row, amount, params, start) for _, row in original.iterrows()]
    dry, wet = np.asarray(pairs).T
    conditions["simulated_without_irrigation_pct"] = dry
    conditions["simulated_with_irrigation_pct"] = wet
    for level in ("nutrients", "irrigation", "combined"):
        scenario = rows[rows.level == level].set_index("record_id").loc[original.index]
        pd.testing.assert_frame_equal(scenario[weather], original[weather])
        expected = conditions.measured_moisture_pct
        if level != "nutrients":
            expected = expected + (wet - dry)
        np.testing.assert_allclose(scenario.hypothetical_moisture_pct, expected)
    return conditions.reset_index()


def sensitivity(tables):
    rows = tables["sensitivity"]
    fields = [k for k in rows if k.endswith(("_pp", "_changed"))]
    keys = ["kind", "level"]
    base = rows[rows.kind == "original"].set_index("record_id")
    rows["original_outside"] = rows.record_id.map(base.outside)
    rows["measured_moisture_pct"] = rows.record_id.map(base.soil_moisture_pct)
    rows["hypothetical_moisture_pct"] = rows.soil_moisture_pct
    rows["irrigation_mm"] = np.where(rows.level.isin(["irrigation", "combined"]),
                                     config.SENSITIVITY_IRRIGATION_MM, 0.0)
    # Keep the same records throughout each sweep or three-way comparison.
    # If one branch leaves the range, move the whole pair to a separate stratum.
    paired = rows.kind.eq("paired")
    outside = rows.outside.ne("") | ~rows.valid
    paired_outside = rows.record_id.isin(rows.loc[paired & outside, "record_id"])
    rows["range_group"] = np.select(
        [rows.kind.eq("extrapolation"), rows.original_outside.ne(""), paired & paired_outside, outside],
        ["elevated", "original outside", "paired edit outside", "edit outside"], default="within")

    def summary(data, by):
        groups = data.groupby(by)
        counts = groups.valid.agg(rows="size", scored="sum")
        return counts.join(groups[fields].mean()).reset_index()

    edited = rows[rows.kind != "original"]
    tables["range_groups"] = summary(edited, keys + ["range_group"])
    for name, mask in (("sweep", edited.range_group == "within"),
                       ("outside", ~edited.range_group.isin(["within", "elevated"])),
                       ("elevated", edited.range_group == "elevated")):
        data = edited.loc[mask]
        farms = summary(data, keys + ["farm"])
        tables[name + "_means"] = summary(data, keys)
        tables[name + "_farms"] = farms
        tables[name + "_farm_sd"] = farms.groupby(keys)[fields].std().reset_index()


def water_metrics(tables, data):
    df = replay(data)
    df["err_et"] = [evapotranspiration(t, h) for t, h in zip(
        df.temperature_c, df.relative_humidity_pct)] - df.estimated_evapotranspiration_mm
    for mode in ("legacy", "physical"):
        df[mode + "_residual"] = [
            transition(r.soil_water_storage_start_mm, r.effective_rainfall_mm,
                       r.irrigation_applied_mm, r.estimated_evapotranspiration_mm,
                       mode=mode).residual for r in df.itertuples()]
    tables["internal_replay"] = df.assign(validation="internal replay consistency")
    errors = []
    for field in ["err_storage", "err_drain", "err_et", "legacy_residual", "physical_residual"]:
        e = df[field]
        errors.append(dict(validation="internal replay consistency", quantity=field,
                           mae_mm=e.abs().mean(), rmse_mm=np.sqrt((e**2).mean()),
                           max_abs_mm=e.abs().max(), bias_mm=e.mean()))
        errors.append(dict(validation="independent physical validation", quantity=field,
                           mae_mm=NA, rmse_mm=NA, max_abs_mm=NA, bias_mm=NA))
    tables["water_errors"] = pd.DataFrame(errors)
    settings = json.loads((config.RESULTS / "digital_twin/settings.json").read_text())
    if (settings["dataset_sha256"] != data.attrs["sha256"]
            or settings["scenarios"] != {k: asdict(v) for k, v in SCENARIOS.items()}):
        raise ValueError("Scenario settings do not match the workbook or scenario definitions")
    params = SoilWaterParams(**settings["parameters"])
    initial = {} if settings["s0"] is None else {"s0": settings["s0"]}

    def run():
        return compare(data, params, seed=settings["seed"], horizon=settings["horizon"], initial=initial)

    scenarios = run()
    checks = scenario_tests()
    checks["identical seeded repeat"] = scenarios.equals(run())
    tables["simulation_checks"] = pd.DataFrame(list(checks.items()), columns=["check", "passed"])
    tables["water_scenarios"] = summarize(scenarios).assign(seed=settings["seed"])
    tables["water_steps"] = scenarios


def policies(tables, data):
    from stable_baselines3 import PPO
    from ppo.evaluate_ppo import SB3Policy
    from ppo.report import EVAL_SEED, paired_steps, episode_metrics
    from ppo.irrigation import HORIZON, EVALUATION
    from ppo.diagnose import split_weather

    root = config.RESULTS / "phase6"
    runs = sorted(root.glob("full_*/settings.json")) or sorted(root.glob("smoke_*/settings.json"))
    if not runs:
        raise FileNotFoundError("No saved Phase 6 evaluation settings")
    folder = runs[-1].parent
    settings = json.loads(runs[-1].read_text())
    train, held = split_weather(data)
    if (settings["dataset_sha256"] != data.attrs["sha256"]
            or set(train.episode_id) != set(settings["train_ids"])
            or set(held.episode_id) != set(settings["eval_ids"])
            or settings["evaluation_seed"] != EVAL_SEED or settings["horizon"] != HORIZON
            or settings["evaluation"] != {k: list(v) for k, v in EVALUATION.items()}
            or list(settings["evaluation"]) != list(EVALUATION)):
        raise ValueError("Phase 6 split, source or evaluation protocol mismatch")
    models, logs = [], []
    for seed in settings["seeds"]:
        name = f"ppo_seed{seed}"
        path = config.MODELS / "phase6" / folder.name / f"{name}.zip"
        model = PPO.load(path, device="cpu")
        log = pd.read_csv(folder / f"{name}_rewards.csv")
        if (model.seed != seed or model.num_timesteps != settings["timesteps_actual"]
                or log.empty or not log.seed.eq(seed).all() or not log.scope.eq(settings["scope"]).all()):
            raise ValueError(f"Phase 6 model or log mismatch for {name}")
        models.append(SB3Policy(model, name))
        logs.append(log.assign(rolling_mean_50=log.episode_reward.rolling(50, min_periods=1).mean()))
    tables["training"] = pd.concat(logs, ignore_index=True)
    curves = tables["training"].groupby("seed")
    trends = []
    for seed, curve in curves:
        width = min(50, len(curve)//2)
        first = curve.episode_reward.head(width).mean()
        last = curve.episode_reward.tail(width).mean()
        trends.append(dict(seed=seed, episodes=len(curve), window=width,
                           early_mean=first, late_mean=last, difference=last-first,
                           convergence_established=NA))
    tables["training_trends"] = pd.DataFrame(trends)
    steps = paired_steps(models, held, settings["evaluation_episodes"])
    ep = episode_metrics(steps)
    for field in list(ep):
        if field.endswith("_fraction"):
            ep[field.replace("_fraction", "_pct")] = 100 * ep.pop(field)
    tables["policy_episodes"] = ep.assign(evaluation_seed=EVAL_SEED + ep.episode)
    tables["storage_trajectory"] = steps.groupby(["policy", "t"]).storage_next.mean().reset_index()
    measures = ep.columns[3:].tolist()
    all_rows = pd.concat([ep, ep.assign(scenario="all")])
    groups = all_rows.groupby(["policy", "scenario"])
    means = groups[measures].mean()
    means["total_irrigation_mm"] = groups.irrigation.sum()
    means["episodes"] = groups.size()
    for name in ("No irrigation", "Always medium", "Random", "Rule-based"):
        means["water_mm_minus_" + name] = means.irrigation - means.loc[name].irrigation.reindex(
            means.index.get_level_values("scenario")).to_numpy()
    tables["policies"] = means.reset_index()
    tables["episode_sd"] = groups[measures].std().reset_index()
    ppo = means.loc[means.index.get_level_values("policy").str.startswith("ppo_seed")]
    tables["seed_means"] = ppo.groupby(level="scenario").mean().reset_index()
    tables["seed_sd"] = ppo.drop(columns="episodes").groupby(level="scenario").std().reset_index()
    return folder.name


def export(out, tables, meta, run):
    from openpyxl.styles import Font, PatternFill
    from ppo.irrigation import LOW, HIGH
    notes = {
        "data SHA256": meta["dataset_sha256"], "labels": meta["label_note"],
        "physical validation": NA, "field water savings": NA,
        "policy run": run, "convergence established": NA,
        "training": "Trailing mean of up to 50 completed episodes per seed",
        "PPO storage band": f"Assumed inclusive range {LOW:g} to {HIGH:g} mm after each step",
        "policy means": "Per episode unless marked total. Water differences subtract named baseline (mm/episode).",
        "seed statistics": "Equal weight per independently trained PPO seed on the same evaluation episodes",
        "classifier": "Leave one farm out. Pooled metrics weight each record equally.",
        "model seed": meta["seed"],
        "calibration": "Inner leave-one-farm-out probabilities at saved outer depths. Normalized class sigmoids.",
        "confidence": "Multiclass sum Brier, natural log loss, top-label ECE",
        "bins": config.RELIABILITY_BINS,
        "sensitivity": "Model sensitivity only. No physical or causal nutrient response.",
        "sweep": "Only original and modified inputs within training ranges. Keep each paired trio together.",
        "outside": "Non-elevated comparisons outside training ranges. See range_groups and per-row flags.",
        "soil SHAP": "Exact raw vote probability by class. Deltas compare the same class and background.",
        "sweep quantiles": str(config.SWEEP_QUANTILES),
        "NPK quantile": config.NPK_QUANTILE,
        "elevated fraction of training span beyond max": config.ELEVATED_SPAN,
        "paired irrigation mm": config.SENSITIVITY_IRRIGATION_MM,
        "SHAP background seed": config.SENSITIVITY_SEED,
        "paired conditions": "Same row weather, fully effective rain, midpoint storage, one deterministic step",
        "moisture": "Classifier uses measured input plus simulated wet minus simulated dry moisture.",
        "units": "Water in mm. _pp is percentage points. _changed is a fraction. _pct is percent.",
        "variation": "Sample SD across farm or seed means, separately from episode SD.",
        "internal replay": "Recorded ET isolates balance. ET error uses the separately estimated demand.",
    }
    tables["protocol"] = pd.DataFrame(list(notes.items()), columns=["item", "detail"])
    folds = pd.read_csv(config.RESULTS / "classifier" / "per_fold.csv")
    tables["fold_settings"] = folds.loc[folds.model.eq("soft_voting"),
        ["held_out_farm", "train_rows", "test_rows", "selected_depths"]].assign(seed=meta["seed"])
    tables["shap_importance"] = tables["shap_values"].groupby("label")[FEATURES].agg(
        lambda v: v.abs().mean()).reset_index()
    payload = {}
    with pd.ExcelWriter(out / "metrics.xlsx", engine="openpyxl") as writer:
        for name in ["protocol", *sorted(set(tables) - {"protocol"})]:
            frame = tables[name].copy()
            frame["scope"] = meta["scope"]
            if name in {"policies", "training", "training_trends", "policy_episodes", "storage_trajectory",
                        "episode_sd", "seed_means", "seed_sd"}:
                frame["policy_run"] = run
            frame = frame.astype(object).where(frame.notna(), NA)
            frame.to_csv(out / f"{name}.csv", index=False)
            payload[name] = frame.to_dict(orient="records")
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="155E56")
                lengths = frame[cell.value].head(100).astype(str).str.len()
                sheet.column_dimensions[cell.column_letter].width = min(
                    80, max(14, len(cell.value)+3, lengths.max()+2))
    (out / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False),
                                      encoding="utf-8")


def build_report(out, tables, meta):
    data = load_rl_data()
    if data.attrs["sha256"] != meta["dataset_sha256"]:
        raise ValueError("Different classifier and twin workbook")
    classification(tables)
    sensitivity(tables)
    tables["paired_conditions"] = paired_conditions(tables["sensitivity"], meta["seed"])
    water_metrics(tables, data)
    run = policies(tables, data)
    export(out, tables, meta, run)
    from .figures import render
    render(out, tables, meta["scope"], run)
    print(f"{meta['scope']} | {len(tables)} tables | 25 figures | {run} | {out}", flush=True)
