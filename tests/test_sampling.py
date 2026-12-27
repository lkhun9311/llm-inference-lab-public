"""Stage 3 sampling: top-k keeps ties and top-p keeps the smallest set that reaches p, at the exact boundaries.

Uniform fp64 logits give probabilities of exactly 0.25 and exact cumulative sums, so a comparison that is off by
its equality case changes how many tokens are kept.
"""
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "stage3"))
from sampling import apply_temperature, top_k_threshold, top_p_asc, top_p_desc  # noqa: E402


def kept(logits):
    return int(torch.isfinite(logits).sum())


class TopK(unittest.TestCase):
    def test_ties_at_the_kth_value_all_survive(self):
        x = torch.tensor([[3.0, 2.0, 2.0, 1.0]])
        out = top_k_threshold(x, 2)
        self.assertEqual(torch.isfinite(out).tolist(), [[True, True, True, False]])
        self.assertTrue(torch.equal(out[torch.isfinite(out)], x[0, :3]))

    def test_k_out_of_range_is_refused(self):
        for k in (0, 5):
            with self.assertRaises(ValueError):
                top_k_threshold(torch.zeros(1, 4), k)


class TopP(unittest.TestCase):
    U = torch.zeros(1, 4, dtype=torch.float64)       # four tokens of probability exactly 0.25

    def test_mass_exactly_p_stops_the_set(self):
        # Descending: the mass before the third token is exactly 0.5, which already reaches p = 0.5.
        self.assertEqual(kept(top_p_desc(self.U, 0.5)), 2)
        # Ascending: the bottom two sum to exactly 0.5 = 1 - p, so they are dropped.
        self.assertEqual(kept(top_p_asc(self.U, 0.5)), 2)

    def test_just_above_p_keeps_one_more(self):
        self.assertEqual(kept(top_p_desc(self.U, 0.5 + 1e-9)), 3)
        self.assertEqual(kept(top_p_asc(self.U, 0.5 + 1e-9)), 3)

    def test_small_p_keeps_the_top_token_and_p_one_keeps_all(self):
        x = torch.tensor([[0.0, 5.0, 1.0]])
        for f in (top_p_desc, top_p_asc):
            self.assertEqual(torch.isfinite(f(x, 1e-6)).tolist(), [[False, True, False]])
            self.assertEqual(kept(f(x, 1.0)), 3)

    def test_p_out_of_range_is_refused(self):
        for f in (top_p_desc, top_p_asc):
            for p in (0.0, 1.5):
                with self.assertRaises(ValueError):
                    f(self.U, p)


class Temperature(unittest.TestCase):
    def test_zero_negative_and_nan_are_refused(self):
        for t in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                apply_temperature(torch.zeros(1, 2), t)


if __name__ == "__main__":
    unittest.main()
