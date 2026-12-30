"""Predict labels from a DataFrame in canonical workbook units."""
import joblib

import config
from . import FEATURES, features


def load_ensemble(training):
    """Verify the reference rows come from the final soft vote's workbook."""
    bundle = joblib.load(config.MODELS / "classifier" / "soft_voting.joblib")
    meta = bundle["metadata"]
    if (training.attrs["sha256"] != meta["dataset_sha256"]
            or training.attrs["source"] != meta["source"]
            or meta["features"] != FEATURES):
        raise ValueError("Training workbook or schema differs from the saved model")
    return bundle["model"], meta


def predict(frame, model_path=None):
    """Load only trusted Joblib artifacts. The default is the soft vote."""
    path = model_path or config.MODELS / "classifier" / "soft_voting.joblib"
    bundle = joblib.load(path)
    if bundle["metadata"]["features"] != FEATURES:
        raise ValueError("Model feature order does not match the classifier schema")
    return bundle["model"].predict(features(frame))
