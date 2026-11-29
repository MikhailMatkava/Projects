import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from regression_baseline import make_models


def change_units(x, column, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be finite and positive")
    changed = np.array(x, dtype=float, copy=True)
    changed[:, column] *= factor
    return changed


def run(seed=42):
    data = load_diabetes(scaled=False)
    train_ids, excluded_ids = train_test_split(
        np.arange(len(data.target)), test_size=0.2, random_state=seed
    )
    x, y = data.data[train_ids], data.target[train_ids]
    changed = change_units(x, column=2, factor=1000)
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    results = {}
    for name, model in {"unscaled_ridge": Ridge(alpha=1.0),
                        "scaled_ridge": make_models()["ridge"]}.items():
        scores = {}
        for units, values in {"original": x, "bmi_times_1000": changed}.items():
            mae = -cross_val_score(model, values, y, cv=folds, scoring="neg_mean_absolute_error")
            scores[units] = float(mae.mean())
        results[name] = scores
    return {
        "dataset": "sklearn.datasets.load_diabetes(scaled=False)",
        "seed": seed,
        "ridge_alpha": 1.0,
        "train_size": len(train_ids),
        "excluded_test_size": len(excluded_ids),
        "cv_folds": 5,
        "changed_feature": "bmi",
        "unit_factor": 1000,
        "mean_cv_mae": results,
        "versions": {"python": platform.python_version(),
                     "numpy": np.__version__, "sklearn": sklearn.__version__},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.seed), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
