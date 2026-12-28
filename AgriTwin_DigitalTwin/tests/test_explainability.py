import numpy as np
import pytest

from classifier import FEATURES, features
from classifier import explainability as ex
from classifier.train_classifier import fit_models
from dataset import load_dataset


def test_exact_shap_reconstructs_unseen_farm_probabilities():
    data = load_dataset()
    held_out = data.farm_id == data.farm_id.iloc[0]
    train = data.loc[~held_out]
    observations = data.loc[held_out].head(3)
    models, _ = fit_models(train)
    model = models["soft_voting"]
    values, background = ex.explain(model, train, observations)

    assert set(background.record_id) <= set(train.record_id)
    assert set(background.farm_id).isdisjoint(observations.farm_id)
    assert list(values.feature_names) == FEATURES
    assert list(values.output_names) == list(model.classes_)
    baseline = model.predict_proba(features(background)).mean(axis=0)
    np.testing.assert_allclose(values.base_values, np.tile(baseline, (len(observations), 1)))
    np.testing.assert_allclose(
        values.base_values + values.values.sum(axis=1),
        model.predict_proba(features(observations)), atol=1e-8, rtol=0,
    )


def test_reject_changed_background_workbook(monkeypatch):
    data = load_dataset()
    data.attrs["sha256"] = "different"
    monkeypatch.setattr(ex, "load_dataset", lambda **kwargs: data)
    with pytest.raises(ValueError, match="workbook"):
        ex.load_training()
