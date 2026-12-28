"""Exact SHAP for the saved, uncalibrated soft-voting probabilities."""
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import VotingClassifier

import config
from dataset import load_dataset
from . import FEATURES, features

OUTPUT = "Uncalibrated soft-voting probability"


def load_training():
    """The final classifier was refitted on every row of this workbook."""
    bundle = joblib.load(config.MODELS / "classifier" / "soft_voting.joblib")
    meta = bundle["metadata"]
    training = load_dataset(allow_missing_features=True)
    if (training.attrs["sha256"] != meta["dataset_sha256"]
            or training.attrs["source"] != meta["source"]
            or meta["features"] != FEATURES):
        raise ValueError("Training workbook or schema differs from the saved model")
    return bundle["model"], training, meta


def explain(model, training, observations, seed=42):
    """Return row x feature x class attributions and the training reference rows."""
    if not isinstance(model, VotingClassifier) or model.voting != "soft":
        raise ValueError("Expected the uncalibrated soft-voting classifier")
    background = training.sample(n=min(32, len(training)), random_state=seed)
    reference = features(background).astype(float)
    x = features(observations).astype(float)

    def probabilities(values):
        # Masked arrays need the feature names expected by the fitted pipelines.
        return model.predict_proba(pd.DataFrame(values, columns=FEATURES))

    explainer = shap.Explainer(
        probabilities, shap.maskers.Independent(reference), algorithm="exact",
        feature_names=FEATURES,
    )
    raw = explainer(x, max_evals=2 ** len(FEATURES), silent=True)
    # ExactExplainer can assign generic output names. Use predict_proba order.
    values = shap.Explanation(
        values=raw.values, base_values=raw.base_values, data=x.to_numpy(),
        feature_names=FEATURES, output_names=list(model.classes_),
    )
    reconstructed = values.base_values + values.values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, model.predict_proba(x), atol=1e-8, rtol=0)
    return values, background


def local_text(row, label, probability):
    """Describe the two largest signed contributions in percentage points."""
    parts = [f"The model assigns {probability:.2%} to {label} stress. "
             f"The average for the training background is {row.base_values:.2%}."]
    names = ["Temperature", "Relative humidity", "Rainfall", "Soil moisture",
             "Soil pH", "Nitrogen", "Phosphorus", "Potassium"]
    for i in np.argsort(-np.abs(row.values))[:2]:
        change = row.values[i]
        direction = "positive" if change > 0 else "negative" if change < 0 else "zero"
        parts.append(f"{names[i]} has a {direction} contribution "
                     f"({change * 100:+.2f} percentage points).")
    return " ".join(parts)


def save_plots(values, classes, predicted, record, scope, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(name, label, title):
        fig = plt.gcf()
        fig.suptitle(f"{title} | {label} stress\n{OUTPUT} | {scope}", y=1.06, fontsize=12)
        fig.savefig(folder / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    for j, label in enumerate(classes):
        shap.plots.beeswarm(values[:, :, j], show=False)
        save(f"summary_{label}", label, "Feature contributions")
        shap.plots.bar(values[:, :, j], show=False)
        save(f"bar_{label}", label, "Mean absolute contribution")
    shap.plots.waterfall(values[0, :, predicted], show=False)
    save("waterfall", classes[predicted], f"Record {record}")


def main():
    model, training, meta = load_training()
    scope = meta["scope"]
    print(f"{scope} | {OUTPUT} | final training rows", flush=True)
    values, background = explain(model, training, training, seed=meta["seed"])
    probabilities = model.predict_proba(features(training))
    predicted = probabilities.argmax(axis=1)
    folder = config.RESULTS / "classifier" / "shap"
    folder.mkdir(parents=True, exist_ok=True)
    global_rows, local_rows = [], []
    notes = [f"{scope} | {OUTPUT} | final training rows",
             f"Training SHA-256 {meta['dataset_sha256']}",
             "Background record IDs " + ", ".join(background.record_id.astype(str)),
             "These contributions describe model outputs only. They do not show cause and effect.",
             meta["label_note"]]
    for j, label in enumerate(model.classes_):
        importance = np.abs(values.values[:, :, j]).mean(axis=0)
        for name, score in zip(FEATURES, importance):
            global_rows.append(dict(scope=scope, output=OUTPUT, stress_class=label,
                                    feature=name, mean_absolute_shap=score))
        for i, record in enumerate(training.record_id):
            local_rows.append(dict(scope=scope, output=OUTPUT, record_id=record,
                                   stress_class=label, predicted_class=model.classes_[predicted[i]],
                                   base_value=values.base_values[i, j], probability=probabilities[i, j],
                                   **dict(zip(FEATURES, values.values[i, :, j]))))
    for i, j in enumerate(predicted):
        text = local_text(values[i, :, j], model.classes_[j], probabilities[i, j])
        notes.append(f"{training.record_id.iloc[i]} | {text}")
    ranked = pd.DataFrame(global_rows).sort_values(
        ["stress_class", "mean_absolute_shap"], ascending=[True, False])
    ranked.to_csv(folder / "global_importance.csv", index=False)
    pd.DataFrame(local_rows).to_csv(folder / "local_contributions.csv", index=False)
    (folder / "explanations.txt").write_text("\n\n".join(notes), encoding="utf-8")
    save_plots(values, model.classes_, predicted[0], training.record_id.iloc[0], scope, folder)
    print(f"Verified {probabilities.size} probabilities. Saved explanations to {folder}")


if __name__ == "__main__":
    main()
