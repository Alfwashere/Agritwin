"""Out-of-fold predictions from previously unseen farms."""
import json

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from . import TARGET, features


def evaluate(data, fit_models):
    groups = data["farm_id"]
    if groups.nunique() < 3:
        raise ValueError("Nested evaluation requires at least three farms")
    predictions, results = [], []
    for train_idx, test_idx in LeaveOneGroupOut().split(data, groups=groups):
        train, test = data.iloc[train_idx], data.iloc[test_idx]
        models, depths = fit_models(train)
        x = features(test)
        rows = test[["record_id", "farm_id", TARGET]].copy()
        for name, model in models.items():
            predicted = model.predict(x)
            rows[name] = predicted
            results.append({
                "held_out_farm": groups.iloc[test_idx[0]], "model": name,
                "train_rows": len(train), "test_rows": len(test),
                "accuracy": accuracy_score(test[TARGET], predicted),
                "macro_f1": f1_score(test[TARGET], predicted, average="macro", zero_division=0),
                "selected_depths": json.dumps(depths),
            })
        predictions.append(rows)
    return pd.concat(predictions).sort_index(), pd.DataFrame(results)
