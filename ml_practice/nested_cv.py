import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split

from ridge_cv import search_ridge


def evaluate_nested(x, y, seed=42):
    x, y = np.asarray(x), np.asarray(y)
    outer = KFold(n_splits=5, shuffle=True, random_state=seed)
    predictions = np.empty(len(y), dtype=float)
    folds = []
    for number, (fit_ids, validation_ids) in enumerate(outer.split(x), start=1):
        search = search_ridge(
            x[fit_ids], y[fit_ids], [0.01, 0.1, 1, 10, 100, 1000], seed=seed
        )
        predicted = search.predict(x[validation_ids])
        predictions[validation_ids] = predicted
        folds.append({
            "fold": number,
            "fit_size": len(fit_ids),
            "validation_size": len(validation_ids),
            "selected_alpha": search.best_params_["ridge__alpha"],
            "inner_selected_cv_mae": float(-search.best_score_),
            "outer_mae": float(mean_absolute_error(y[validation_ids], predicted)),
        })
    return {
        "folds": folds,
        "outer_mae_mean": float(np.mean([fold["outer_mae"] for fold in folds])),
        "outer_mae_std": float(np.std([fold["outer_mae"] for fold in folds])),
        "pooled_outer_mae": float(mean_absolute_error(y, predictions)),
    }


def run(seed=42):
    data = load_diabetes(scaled=False)
    train_ids, excluded_ids = train_test_split(
        np.arange(len(data.target)), test_size=0.2, random_state=seed
    )
    return {
        "dataset": "sklearn.datasets.load_diabetes(scaled=False)",
        "seed": seed,
        "train_pool_size": len(train_ids),
        "excluded_test_size": len(excluded_ids),
        "outer_folds": 5,
        "inner_folds": 5,
        "evaluation": evaluate_nested(data.data[train_ids], data.target[train_ids], seed),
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
