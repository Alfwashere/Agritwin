"""Small protocol checks without rebuilding the complete paper report."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import config
from classifier import FEATURES, TARGET
from classifier.explainability import load_training
from dataset import load_rl_data
from digital_twin.nutrients import NPK, SOIL_FIELDS
from experiments.held_out import predict_fold, refit
from experiments.metrics import CLASSES, NA, build_report, sensitivity, water_metrics
from experiments import paper


def test_fold_grid_pairing_and_metrics(tmp_path):
    template, data, meta = load_training()
    farm = data.farm_id.min()
    train = data[data.farm_id != farm]
    test = data[data.farm_id == farm].drop_duplicates(TARGET)
    original = test.copy(deep=True)
    folder = config.RESULTS / "classifier"
    depths = pd.read_csv(folder / "per_fold.csv")
    assert json.loads((folder / "metadata.json").read_text(encoding="utf-8")) == meta
    settings = json.loads(depths[(depths.held_out_farm == farm)
                                 & (depths.model == "soft_voting")].selected_depths.iloc[0])
    vote, calibrators = refit(template, train, settings, meta["seed"])
    saved = pd.read_csv(folder / "out_of_fold.csv").set_index("record_id")
    with pytest.raises(ValueError, match="Held-out"):
        predict_fold(vote, calibrators, data, test, saved)
    preds, shap, rows = predict_fold(vote, calibrators, train, test, saved)
    pd.testing.assert_frame_equal(original, test)
    assert set(rows.record_id) == set(test.record_id)
    assert set(rows.farm) == {farm}
    for field in SOIL_FIELDS:
        grid = rows[rows.kind == field]
        assert len(grid) == len(test)*len(config.SWEEP_QUANTILES)
        assert grid[field].between(train[field].min(), train[field].max()).all()
    for field in NPK:
        assert rows.loc[rows.kind == "extrapolation", field].gt(train[field].max()).all()
        assert rows.loc[rows.level.isin(["combined", "nutrients"]), field].eq(
            train[field].quantile(config.NPK_QUANTILE)).all()
    paired = rows[rows.kind == "paired"]
    for field in ("temperature_c", "relative_humidity_pct", "rainfall_mm"):
        assert paired.groupby("record_id")[field].nunique().eq(1).all()
    for key in ("irrigation", "combined"):
        assert (paired.level == key).sum() == len(test)
    np.testing.assert_allclose(paired[paired.level == "irrigation"].soil_moisture_pct,
                               paired[paired.level == "combined"].soil_moisture_pct)
    np.testing.assert_allclose(preds[CLASSES].sum(axis=1), 1)
    for label in CLASSES:
        local = shap[shap.label == label]
        np.testing.assert_allclose(local.base + local[FEATURES].sum(axis=1),
                                   preds[preds.model == "soft_voting"][label])
    tables = dict(sensitivity=rows, predictions=preds, shap_values=shap)
    build_report(tmp_path, tables, meta)
    assert "elevated_NPK" not in set(tables["sweep_means"].level)
    assert tables["sweep_means"].query("kind == 'paired'").scored.nunique() == 1
    assert tables["range_groups"].rows.sum() == len(rows) - len(test)
    assert tables["classification"].query("farm == 'all'").n.eq(len(test)).all()
    assert len(tables["paired_conditions"]) == len(test)
    episodes = tables["policy_episodes"]
    assert episodes.groupby("episode").evaluation_seed.nunique().eq(1).all()
    np.testing.assert_allclose(episodes[["below_pct", "inside_pct", "above_pct"]].sum(axis=1), 100)
    np.testing.assert_allclose(episodes.filter(regex="^action_").sum(axis=1), 100)
    overall = tables["policies"].query("scenario == 'all'").set_index("policy")
    np.testing.assert_allclose(overall.total_irrigation_mm, episodes.groupby("policy").irrigation.sum())
    seed_sd = tables["seed_sd"].query("scenario == 'all'").reward.iloc[0]
    assert seed_sd == pytest.approx(overall[overall.index.str.startswith("ppo_seed")].reward.std())
    for key in ("raw", "cal"):
        np.testing.assert_allclose(rows[[f"{key}_{c}_pp" for c in CLASSES]].sum(axis=1),
                                   0, atol=1e-10)
    payload = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    with pd.ExcelFile(tmp_path / "metrics.xlsx") as workbook:
        assert set(workbook.sheet_names) == set(payload) == {p.stem for p in tmp_path.glob("*.csv")}
        for frame in [pd.read_excel(workbook, "water_errors"), pd.read_csv(tmp_path / "water_errors.csv"),
                      pd.DataFrame(payload["water_errors"])]:
            physical = frame.validation == "independent physical validation"
            assert physical.any() and frame.loc[physical, "mae_mm"].eq(NA).all()
    for table in payload.values():
        assert all(row["scope"] == meta["scope"] for row in table)
    figures = sorted(tmp_path.glob("*.png"))
    assert [int(p.name[:2]) for p in figures] == list(range(1, 26))
    for path in figures:
        with Image.open(path) as image:
            assert min(image.info["dpi"]) >= 300
            image.verify()


def test_legacy_report_path_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "RESULTS", config.ROOT / "results" / "legacy")
    with pytest.raises(ValueError, match="legacy"):
        paper.main()


def test_replay_is_not_field_validation():
    tables = {}
    water_metrics(tables, load_rl_data())
    errors = tables["water_errors"]
    physical = errors[errors.validation == "independent physical validation"]
    assert len(physical) and physical.filter(regex="_mm$").eq(NA).all().all()
    assert tables["simulation_checks"].passed.all()


def test_outside_branch_keeps_whole_trio_separate():
    # Exercise the grouping logic on unscored input copies from the sample workbook.
    _, data, _ = load_training()
    sample = data.iloc[:2].rename(columns={"farm_id": "farm"})
    rows = pd.concat([sample.assign(kind=kind, level=level, valid=True, outside="")
                      for kind, level in [("original", "original"), ("paired", "irrigation"),
                                          ("paired", "nutrients"), ("paired", "combined")]],
                     ignore_index=True)
    rows.loc[(rows.record_id == rows.record_id.iloc[0]) & (rows.level == "irrigation"),
             "outside"] = "soil_moisture_pct"
    tables = dict(sensitivity=rows)
    sensitivity(tables)
    assert set(tables["outside_means"].level) == {"irrigation", "nutrients", "combined"}
    assert tables["outside_means"].rows.eq(1).all()
    assert tables["sweep_means"].rows.eq(1).all()
