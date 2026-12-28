import joblib
import numpy as np
import pandas as pd
import pytest

from classifier import FEATURES, TARGET, features
from classifier.evaluate_classifier import evaluate
from classifier.predict import predict
from classifier.train_classifier import fit_models
from dataset import CLASSIFIER, DatasetError, SCHEMA, load_dataset


def test_training_missing_values(tmp_path):
    data = load_dataset().head(5).copy()
    data.loc[0, "soil_ph"] = np.nan
    path = tmp_path / "missing.xlsx"
    data.to_excel(path, sheet_name=CLASSIFIER, index=False)
    options = dict(path=path, units=SCHEMA[CLASSIFIER])
    with pytest.raises(DatasetError):
        load_dataset(**options)
    loaded = load_dataset(**options, allow_missing_features=True)
    assert pd.isna(loaded.soil_ph.iloc[0])
    data.loc[1, TARGET] = None
    data.to_excel(path, sheet_name=CLASSIFIER, index=False)
    with pytest.raises(DatasetError, match=TARGET):
        load_dataset(**options, allow_missing_features=True)


def test_inputs():
    data = load_dataset().head(2)
    assert list(features(data.iloc[:, ::-1])) == FEATURES
    assert not {"record_id", "farm_id", TARGET}.intersection(FEATURES)
    with pytest.raises(ValueError):
        features(data.drop(columns="soil_ph"))
    with pytest.raises(DatasetError):
        features(data.assign(soil_ph=15))
    with pytest.raises(DatasetError):
        features(data[FEATURES] * np.nan)


def test_outer_farms():
    data = load_dataset()
    held_out = []

    def fit(train):
        farm, = set(data.farm_id) - set(train.farm_id)
        held_out.append(farm)
        assert set(train.index) == set(data.index[data.farm_id != farm])

        from sklearn.dummy import DummyClassifier
        baseline = DummyClassifier().fit(features(train), train[TARGET])

        class CheckTestRows:
            def predict(self, x):
                assert (data.loc[x.index, "farm_id"] == farm).all()
                return baseline.predict(x)

        return {"check": CheckTestRows()}, {}

    oof, folds = evaluate(data, fit)
    assert sorted(held_out) == sorted(data.farm_id.unique())
    assert oof.record_id.tolist() == data.record_id.tolist()
    assert folds.test_rows.sum() == len(data)


def test_grouped_search_imputation_and_vote(tmp_path, monkeypatch):
    from sklearn.model_selection import GridSearchCV

    data = load_dataset()
    data.loc[0, "temperature_c"] = np.nan
    original = GridSearchCV.fit
    searches = []

    def checked_fit(self, x, y):
        for train, valid in self.cv:
            assert set(data.farm_id.iloc[train]).isdisjoint(data.farm_id.iloc[valid])
        assert x.isna().any().any()
        assert self.estimator["impute"].strategy == "median"
        searches.append(self)
        return original(self, x, y)

    monkeypatch.setattr(GridSearchCV, "fit", checked_fit)
    models, _ = fit_models(data)
    assert len(searches) == 2
    x = features(data)
    vote = models["soft_voting"]
    expected = (models["random_forest"].predict_proba(x)
                + models["gradient_boosting"].predict_proba(x)) / 2
    np.testing.assert_allclose(vote.predict_proba(x), expected)
    path = tmp_path / "vote.joblib"
    joblib.dump({"model": vote, "metadata": {"features": FEATURES}}, path)
    np.testing.assert_array_equal(predict(data.iloc[:, ::-1], path), vote.predict(x))
