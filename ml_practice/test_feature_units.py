import unittest

import numpy as np

from feature_units import change_units, run
from regression_baseline import make_models


class FeatureUnitsTests(unittest.TestCase):
    def test_change_units_preserves_input_and_other_columns(self):
        original = np.array([[1, 2], [3, 4]])
        changed = change_units(original, 1, 1000)
        np.testing.assert_array_equal(original, [[1, 2], [3, 4]])
        np.testing.assert_array_equal(changed, [[1, 2000], [3, 4000]])
        for factor in (0, -1, float("nan"), float("inf")):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                change_units(original, 1, factor)

    def test_pipeline_predictions_are_invariant_to_unit_change(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(40, 3))
        y = 2 * x[:, 0] - 3 * x[:, 1] + rng.normal(scale=0.1, size=40)
        first = make_models()["ridge"].fit(x[:30], y[:30])
        changed = change_units(x, 1, 1000)
        second = make_models()["ridge"].fit(changed[:30], y[:30])
        np.testing.assert_allclose(first.predict(x[30:]), second.predict(changed[30:]), atol=1e-10)

    def test_cv_report_is_reproducible(self):
        report = run()
        self.assertEqual(report, run())
        scores = report["mean_cv_mae"]["scaled_ridge"]
        self.assertAlmostEqual(scores["original"], scores["bmi_times_1000"], places=9)


if __name__ == "__main__":
    unittest.main()
