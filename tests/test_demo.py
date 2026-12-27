import unittest

import numpy as np
from scipy.sparse import csr_matrix

from demo import do_some_training_WARP, fit, recommend


class DemoTests(unittest.TestCase):
    def test_one_margin_update(self):
        # One positive book and one possible negative, starting from zero.
        loss, weights = fit([[1, 0]], steps=1)
        self.assertAlmostEqual(loss, 1.0)
        np.testing.assert_allclose(weights, [[0.1, -0.1], [0.0, 0.0]])

    def test_empty_input(self):
        with self.assertRaisesRegex(ValueError, "at least one interaction"):
            fit([[0, 0]], steps=1)

    def test_sparse_index_width(self):
        # A 64-bit index of 1 must remain 1 when passed to the Cython kernel.
        train = csr_matrix([[0.0, 1.0]])
        train.indptr = train.indptr.astype(np.int64)
        train.indices = train.indices.astype(np.int64)
        loss, weights = do_some_training_WARP(train, 0.1, 0.0, 1.0, 1, None, 1.0)
        self.assertAlmostEqual(loss, 1.0)
        np.testing.assert_allclose(weights, [[0.0, 0.0], [-0.1, 0.1]])

    def test_negative_scores_and_seen_books(self):
        weights = np.array([[5, -2, -1], [0, 0, 0], [0, 0, 0]])
        ranked = recommend([1, 0, 0], weights, k=3)
        self.assertEqual(ranked.tolist(), [2, 1])

    def test_all_books_seen(self):
        loss, weights = fit([[1, 1]], steps=1)
        self.assertEqual(loss, 0.0)
        self.assertEqual(recommend([1, 1], weights).size, 0)


if __name__ == "__main__":
    unittest.main()
