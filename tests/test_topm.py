"""Checks for the top-m field score and the rule that selects m."""
import unittest

import numpy as np
import torch

from src.evaluation.topm_selection import choose
from src.experiments.field_topm_fantasyid import top_m_scores
from src.models.field_patchcore import field_scores


class TopM(unittest.TestCase):
    def setUp(self):
        self.maps = torch.rand(4, 12, 18, generator=torch.Generator().manual_seed(0))
        self.boxes = {"name": (1, 2, 9, 5), "date": (10, 6, 12, 8)}

    def test_m1_is_the_current_field_score(self):
        np.testing.assert_allclose(top_m_scores(self.maps, self.boxes, 1), field_scores(self.maps, self.boxes))

    def test_mean_of_largest_and_cap_at_field_size(self):
        scores = top_m_scores(self.maps, self.boxes, 9)
        name = np.sort(self.maps[0, 2:5, 1:9].numpy().ravel())[-9:].mean()
        date = self.maps[0, 6:8, 10:12].numpy().mean()  # four cells only
        np.testing.assert_allclose(scores[0], [name, date], rtol=1e-6)

    def test_rule(self):
        self.assertEqual(choose({1: 0.870, 5: 0.875, 9: 0.879}), 1)    # gain below 0.01
        self.assertEqual(choose({1: 0.870, 5: 0.885, 9: 0.883}), 5)
        self.assertEqual(choose({1: 0.870, 5: 0.885, 9: 0.890}), 9)
        self.assertEqual(choose({1: 0.870, 5: 0.8851, 9: 0.8853}), 5)  # tie at three decimals


if __name__ == "__main__":
    unittest.main()
