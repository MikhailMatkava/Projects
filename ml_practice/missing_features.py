import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(), Ridge(alpha=1.0),
    )


def run(seed=42):
    data = load_diabetes(scaled=False)
    train_ids, excluded_ids = train_test_split(
        np.arange(len(data.target)), test_size=0.2, random_state=seed
    )
    x, y = data.data[train_ids], data.target[train_ids]
    uniforms = np.random.default_rng(seed).random(x.shape)
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    results = []
    for rate in (0.0, 0.1, 0.3):
        mask = uniforms < rate
        values = x.copy()
        values[mask] = np.nan
        scores = -cross_val_score(
            make_model(), values, y, cv=folds, scoring="neg_mean_absolute_error",
            error_score="raise",
        )
        results.append({
            "requested_missing_fraction": rate,
            "actual_missing_fraction": float(mask.mean()),
            "missing_values": int(mask.sum()),
            "cv_mae_mean": float(scores.mean()),
            "cv_mae_std": float(scores.std()),
        })
    return {
        "dataset": "sklearn.datasets.load_diabetes(scaled=False)",
        "seed": seed,
        "train_size": len(train_ids),
        "excluded_test_size": len(excluded_ids),
        "cv_folds": 5,
        "imputation": "training-fold median",
        "missingness": "synthetic random feature entries, independent of target",
        "results": results,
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
