import unittest

import numpy as np
from gensim.models import KeyedVectors
from scipy.sparse import csr_matrix

from lib.model import OOS, reject
from lib.vectors import mean_word_vectors, nearest_matches


class VectorTests(unittest.TestCase):
    def test_mean_vectors_preserve_repetitions_and_report_coverage(self):
        words = KeyedVectors(vector_size=2)
        words.add_vectors(["runs", "cat"], [[3, 0], [0, 3]])
        matrix, coverage = mean_word_vectors(
            ["Runs runs cat missing", "missing", "..."], words
        )
        np.testing.assert_array_equal(matrix, [[2, 1], [0, 0], [0, 0]])
        self.assertEqual(coverage, [(3, 4), (0, 1), (0, 0)])

    def test_cosine_batching_first_tie_and_nonpositive_rejection(self):
        train = np.array([[2.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
        queries = np.array([[1.0, 0.0], [0.0, 0.0], [-1.0, -1.0], [0.0, 1.0]])
        expected = [("first", 1.0, 0), (OOS, 0.0, None), (OOS, 0.0, None), ("third", 1.0, 2)]
        for matrix in (np.asarray, csr_matrix):
            for batch_size in (1, 2, 128):
                with self.subTest(matrix=matrix, batch_size=batch_size):
                    matches = nearest_matches(
                        matrix(queries), matrix(train), ["first", "second", "third"], batch_size
                    )
                    self.assertEqual(matches, expected)
                    self.assertEqual(reject(*matches[1][:2], threshold=0), OOS)
