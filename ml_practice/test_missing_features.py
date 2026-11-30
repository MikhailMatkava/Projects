import unittest

import numpy as np

from missing_features import make_model, run


class MissingFeaturesTests(unittest.TestCase):
    def test_imputer_statistics_use_training_values_only(self):
        model = make_model().fit([[1, 2], [3, np.nan], [5, 6]], [1, 2, 3])
        imputer = model.named_steps["simpleimputer"]
        np.testing.assert_array_equal(imputer.statistics_, [3, 4])
        predicted = model.predict([[1000, np.nan], [np.nan, 2000]])
        self.assertTrue(np.isfinite(predicted).all())
        np.testing.assert_array_equal(imputer.statistics_, [3, 4])

    def test_empty_training_column_keeps_prediction_shape(self):
        model = make_model().fit([[1, np.nan], [2, np.nan], [3, np.nan]], [2, 4, 6])
        predicted = model.predict([[4, np.nan], [5, np.nan]])
        self.assertEqual(predicted.shape, (2,))
        self.assertTrue(np.isfinite(predicted).all())

    def test_report_is_reproducible_with_nested_missingness(self):
        report = run()
        self.assertEqual(report, run())
        counts = [row["missing_values"] for row in report["results"]]
        self.assertEqual(counts[0], 0)
        self.assertTrue(all(a < b for a, b in zip(counts, counts[1:])))
        for row in report["results"]:
            self.assertTrue(np.isfinite(row["cv_mae_mean"]))


if __name__ == "__main__":
    unittest.main()
