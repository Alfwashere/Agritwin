"""Calibrate saved soft votes from predictions on held-out training farms."""
from hashlib import sha256

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

import config
from . import TARGET, features
from .train_classifier import fit_models


def held_out_probabilities(training, classes):
    """Tune temporary models inside each split, excluding the entire test farm."""
    probabilities = np.empty((len(training), len(classes)))
    groups = training["farm_id"]
    for train, test in LeaveOneGroupOut().split(training, groups=groups):
        models, _ = fit_models(training.iloc[train])
        vote = models["soft_voting"]
        if not np.array_equal(vote.classes_, classes):
            raise ValueError("Missing class in farm-grouped calibration split")
        probabilities[test] = vote.predict_proba(features(training.iloc[test]))
    return probabilities


def load_calibrator(training, model):
    folder = config.MODELS / "classifier"
    path = folder / "soft_voting_calibrator.joblib"
    metadata = dict(dataset_sha256=training.attrs["sha256"],
                    model_sha256=sha256((folder / "soft_voting.joblib").read_bytes()).hexdigest(),
                    classes=list(model.classes_), source=training.attrs["source"],
                    method="One-vs-rest sigmoid with normalization, leave one farm out",
                    farms=training.farm_id.nunique(), rows=len(training))
    if path.exists():
        bundle = joblib.load(path)
        if bundle["metadata"] != metadata:
            raise ValueError("Calibrator does not match this ensemble, method or workbook")
        return bundle["calibrators"]

    raw = held_out_probabilities(training, model.classes_)
    calibrators = fit_sigmoids(raw, training[TARGET], model.classes_)
    with path.open("xb") as stream:
        joblib.dump(dict(metadata=metadata, calibrators=calibrators), stream)
    return calibrators


def fit_sigmoids(raw, targets, classes):
    calibrators = []
    for i, label in enumerate(classes):
        # Fit one sigmoid on each class probability, then normalize at inference.
        sigmoid = LogisticRegression(alpha=0.0)
        sigmoid.fit(raw[:, [i]], targets == label)
        calibrators.append(sigmoid)
    return calibrators


def calibrate(calibrators, raw):
    scores = np.column_stack([sigmoid.predict_proba(raw[:, [i]])[:, 1]
                              for i, sigmoid in enumerate(calibrators)])
    return scores / scores.sum(axis=1, keepdims=True)
