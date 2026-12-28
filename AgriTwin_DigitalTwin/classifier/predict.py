"""Predict labels from a DataFrame in canonical workbook units."""
import joblib

import config
from . import FEATURES, features


def predict(frame, model_path=None):
    """Load only trusted Joblib artifacts. The default is the soft vote."""
    path = model_path or config.MODELS / "classifier" / "soft_voting.joblib"
    bundle = joblib.load(path)
    if bundle["metadata"]["features"] != FEATURES:
        raise ValueError("Model feature order does not match the classifier schema")
    return bundle["model"].predict(features(frame))
