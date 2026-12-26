"""Compare finite-design probabilities and work to explicit permutations."""
from fractions import Fraction
from itertools import permutations
from math import factorial
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from cover_time import completion


class TestCoverage(unittest.TestCase):
    def test_all_permutations(self):
        hits = ["a", "b", None, "b", "c", "a"]
        costs = [1, 4, 2, 8, 3, 5]
        n = len(hits)
        for targets in ({"a"}, {"b", "c"}, {"a", "b"}, {"a", "b", "c"}):
            starts = work = 0
            hist = [0]*(n+1)
            for order in permutations(range(n)):
                seen = set()
                for j, i in enumerate(order, 1):
                    work += costs[i]
                    seen.add(hits[i])
                    if targets <= seen:
                        starts += j
                        hist[j] += 1
                        break
            cdf, mean, calls = completion(hits, costs, targets)
            self.assertEqual(mean, Fraction(starts, factorial(n)))
            self.assertEqual(calls, Fraction(work, factorial(n)))
            for k in range(n+1):
                self.assertEqual(cdf[k], Fraction(sum(hist[:k+1]), factorial(n)))

    def test_unseen_branch(self):
        self.assertEqual(completion(["a", None], [1, 3], {"b"}), ((0, 0, 0), None, None))

    def test_each_start_essential(self):
        self.assertEqual(completion([1, 2, 3], [9, 2, 5], {1, 2, 3}), ((0, 0, 0, 1), 3, 16))


if __name__ == "__main__":
    unittest.main()
