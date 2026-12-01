import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import KFold

from nested_cv import evaluate_nested, run
from ridge_cv import search_ridge


class NestedCVTests(unittest.TestCase):
    def test_search_only_receives_outer_training_rows(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 3))
        y = 2 * x[:, 0] + rng.normal(size=30)
        with patch("nested_cv.search_ridge", wraps=search_ridge) as search:
            report = evaluate_nested(x, y)
        splits = list(KFold(n_splits=5, shuffle=True, random_state=42).split(x))
        self.assertEqual(len(search.call_args_list), 5)
        for call, (fit_ids, validation_ids), fold in zip(search.call_args_list, splits, report["folds"]):
            np.testing.assert_array_equal(call.args[0], x[fit_ids])
            np.testing.assert_array_equal(call.args[1], y[fit_ids])
            self.assertEqual(fold["validation_size"], len(validation_ids))
            self.assertEqual(set(fit_ids) & set(validation_ids), set())
        self.assertEqual(sum(fold["validation_size"] for fold in report["folds"]), len(y))

    def test_full_report_is_reproducible_and_metrics_agree(self):
        report = run()
        self.assertEqual(report, run())
        self.assertEqual(report["excluded_test_size"], 89)
        evaluation = report["evaluation"]
        weighted = sum(fold["outer_mae"] * fold["validation_size"]
                       for fold in evaluation["folds"]) / report["train_pool_size"]
        self.assertAlmostEqual(evaluation["pooled_outer_mae"], weighted)
        self.assertTrue(np.isfinite(evaluation["pooled_outer_mae"]))


if __name__ == "__main__":
    unittest.main()
