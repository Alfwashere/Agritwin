"""Tune within farm groups, then refit final pipelines after evaluation."""
from importlib.metadata import version
import json
import platform

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

import config
from dataset import load_dataset
from . import FEATURES, TARGET, features
from .evaluate_classifier import evaluate

SEED = 42


def fit_models(train, seed=SEED):
    x = features(train)
    y = train[TARGET]
    groups = train["farm_id"]
    cv = GroupKFold(n_splits=min(3, groups.nunique()))
    splits = list(cv.split(x, y, groups))
    if any(y.iloc[i].nunique() < 2 for i, _ in splits):
        raise ValueError("Each inner training split requires at least two classes")
    candidates = {
        "random_forest": (RandomForestClassifier(n_estimators=100, random_state=seed), [5, None]),
        "gradient_boosting": (GradientBoostingClassifier(n_estimators=50, random_state=seed), [1, 2]),
    }
    tuned = {}
    depths = {}
    for name, (model, depths_grid) in candidates.items():
        pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", model),
        ])
        search = GridSearchCV(pipeline, {"model__max_depth": depths_grid}, cv=splits,
                              scoring="f1_macro", refit=False, error_score="raise")
        search.fit(x, y)
        tuned[name] = pipeline.set_params(**search.best_params_)
        depths[name] = search.best_params_["model__max_depth"]

    vote = VotingClassifier(list(tuned.items()), voting="soft", weights=[1, 1])
    vote.fit(x, y)
    # VotingClassifier encodes labels internally. Fit standalone pipelines
    # on the original strings so they also return stress labels directly.
    models = {name: pipeline.fit(x, y) for name, pipeline in tuned.items()}
    models["soft_voting"] = vote
    return models, depths


def main():
    data = load_dataset(allow_missing_features=True)
    source = data.attrs["source"]
    label = f"{source}-data, simulation-based"
    print(label, data.attrs["sha256"], flush=True)
    results = config.RESULTS / "classifier"
    models_dir = config.MODELS / "classifier"
    results.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    oof, folds = evaluate(data, fit_models)
    models, depths = fit_models(data)
    metadata = {
        "source": source, "scope": label, "dataset_sha256": data.attrs["sha256"],
        "features": FEATURES, "target": TARGET, "seed": SEED,
        "python": platform.python_version(),
        "versions": {lib: version(lib) for lib in ("scikit-learn", "joblib", "numpy", "pandas", "scipy")},
        "final_max_depth": depths,
        "evaluation": "Leave one farm out, inner GroupKFold up to 3 splits, macro F1",
        "label_note": data.attrs.get("label_note") or "Label provenance unverified",
    }
    print(metadata["label_note"])
    for name, model in models.items():
        joblib.dump({"model": model, "metadata": metadata}, models_dir / f"{name}.joblib")
    oof.to_csv(results / "out_of_fold.csv", index=False)
    folds.to_csv(results / "per_fold.csv", index=False)
    (results / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(folds.groupby("model")[["accuracy", "macro_f1"]].mean())


if __name__ == "__main__":
    main()
