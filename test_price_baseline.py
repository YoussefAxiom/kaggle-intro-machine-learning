import numpy as np
import unittest

import price_baseline


class BaselineTest(unittest.TestCase):
    def test_mean_baseline_predicts_one_value_for_every_row(self):
        predictions = price_baseline.mean_baseline([1.0, 2.0, 3.0], [[0], [0], [0], [0]])
        self.assertEqual(len(predictions), 4)
        self.assertTrue(np.allclose(predictions, 2.0))

    def test_mae_of_a_perfect_prediction_is_zero(self):
        mae, rmse = price_baseline.evaluate("perfect", [1.0, 2.0], [1.0, 2.0])
        self.assertEqual(mae, 0.0)
        self.assertEqual(rmse, 0.0)

    def test_mae_and_rmse_differ_when_one_error_is_large(self):
        mae, rmse = price_baseline.evaluate("skewed", [0.0, 0.0], [0.0, 3.0])
        self.assertAlmostEqual(mae, 1.5)
        self.assertAlmostEqual(rmse, float(np.sqrt(4.5)))

    def test_split_keeps_every_row_once(self):
        x = [[i] for i in range(40)]
        y = list(range(40))
        x_train, x_test, y_train, y_test = price_baseline.split(x, y)
        self.assertEqual(len(x_train) + len(x_test), 40)
        self.assertEqual(sorted(y_train + y_test), list(range(40)))

    def test_baseline_beats_nothing_on_constant_target(self):
        predictions = price_baseline.mean_baseline([5.0, 5.0], [[0], [0]])
        self.assertTrue(np.allclose(predictions, 5.0))


if __name__ == "__main__":
    unittest.main()
