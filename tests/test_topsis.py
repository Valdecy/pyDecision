import unittest

import numpy as np

from pyDecision.algorithm import topsis_method


class TestTopsis(unittest.TestCase):
    def test_integer_scores_use_the_full_column_norm(self):
        # The first alternative wins on benefit, the second on cost.
        benefit = 20 / np.sqrt(100**2 + 80**2)
        cost = 10 / np.sqrt(20**2 + 10**2)
        expected = np.array([benefit, cost]) / (benefit + cost)
        for dtype in (np.uint8, np.int8, np.float64):
            with self.subTest(dtype=dtype):
                data = np.array([[100, 20], [80, 10]], dtype=dtype)
                original = data.copy()
                scores = topsis_method(data, [0.5, 0.5], ['max', 'min'],
                                       graph=False, verbose=False)
                np.testing.assert_allclose(scores, expected)
                np.testing.assert_array_equal(data, original)

    def test_column_units_do_not_change_the_ranking(self):
        data = np.array([[1.6, 6.0], [1.0, 5.0], [0.8, 7.0]])
        weights = [0.6, 0.4]
        criteria = ['max', 'min']
        expected = topsis_method(data, weights, criteria, graph=False, verbose=False)
        for factor in (1e-200, 1e308):
            with self.subTest(factor=factor):
                scaled = data * [factor, 1.0]
                with np.errstate(over='raise', invalid='raise', divide='raise'):
                    scores = topsis_method(scaled, weights, criteria,
                                           graph=False, verbose=False)
                np.testing.assert_allclose(scores, expected)


if __name__ == '__main__':
    unittest.main()
