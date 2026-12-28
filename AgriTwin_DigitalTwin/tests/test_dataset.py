from hashlib import sha256

import pytest
from openpyxl import load_workbook

import config
from dataset import CLASSIFIER, TWIN, DatasetError, load_dataset, validate, SCHEMA
from digital_twin.weather_model import load_rl_data


def test_sample():
    assert len(load_dataset()) == 180
    data = load_rl_data()
    assert len(data) == 160
    assert data.attrs["source"] == "sample"
    assert data.attrs["sha256"] == sha256(config.SAMPLE.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="sample workbook"):
        load_dataset(source="real")


@pytest.mark.parametrize("sheet", [CLASSIFIER, TWIN])
def test_template_mapping_and_version(tmp_path, sheet):
    book = load_workbook(config.SAMPLE.with_name("Data_Collection_Template.xlsx"))
    table = book[sheet]
    sample = load_dataset(sheet)
    table.append(sample.iloc[0].tolist())
    index = list(sample.columns).index("temperature_c") + 1
    table.cell(1, index).value = "temperature"
    path = tmp_path / "input.xlsx"
    book.save(path)
    with pytest.raises(DatasetError, match="Missing column"):
        load_dataset(sheet, path)
    options = dict(source="real", column_map={"temperature": "temperature_c"})
    loaded = load_dataset(sheet, path, **options)
    assert loaded.attrs["source"] == "real"
    assert loaded.temperature_c.iloc[0] == sample.temperature_c.iloc[0]
    table.cell(2, index).value = 0
    book.save(path)
    assert loaded.attrs["sha256"] != load_dataset(sheet, path, **options).attrs["sha256"]
    for field, unit, *_ in book["Data_Dictionary"].rows:
        if field.value == "temperature_c":
            unit.value = "F"
    book.save(path)
    with pytest.raises(DatasetError, match="units"):
        load_dataset(sheet, path, **options)


def test_combined_report(tmp_path):
    data = load_dataset().head(2).copy()
    data["record_id"] = "same"
    data["soil_ph"] = [15, -1]
    data["rainfall_mm"] = [" ", "bad"]
    data["crop_stress_label"] = ["Low", "Unknown"]
    path = tmp_path / "bad.xlsx"
    data.to_excel(path, sheet_name=CLASSIFIER, index=False)
    with pytest.raises(DatasetError) as error:
        load_dataset(path=path)
    report = error.value.report
    assert report["missing"] == {"rainfall_mm": [2]}
    assert report["duplicates"] == [2, 3]
    assert report["invalid"] == {"soil_ph": [2, 3], "rainfall_mm": [3], "crop_stress_label": [3]}
    assert "temperature_c" in report["units"]


def test_transition_keys_and_optional_reward():
    data = load_rl_data().head(3).drop(columns="simulated_reward")
    data["time_step"] = [1, 1, 2.5]
    report = validate(data, TWIN, SCHEMA[TWIN])
    assert report["duplicates"] == [2, 3]
    assert report["invalid"] == {"time_step": [4]}
    assert not report["schema"]


def test_output_separation():
    assert set(config.output_dirs("real")).isdisjoint(config.output_dirs("sample"))
    with pytest.raises(ValueError):
        config.output_dirs("other")
