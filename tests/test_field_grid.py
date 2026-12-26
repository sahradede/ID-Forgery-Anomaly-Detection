import unittest

import numpy as np
import torch

from src.experiments.field_grid import GRID, raw_scores
from src.models.field_patchcore import field_scores, nn_maps


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(5, 4, 4, 8, generator=torch.Generator().manual_seed(42))
        self.boxes = dict(left=(0,0,2,4), single=(3,3,4,4))
        self.ids = np.array([0,0,1,1,2])

    def test_grid_with_repeated_cards(self):
        actual = raw_scores(self.x, self.x, self.boxes, self.ids)
        self.assertEqual(actual.shape, (5,12,2))
        for j, card in enumerate(self.ids):
            memory = self.x[self.ids != card].flatten(0,2)
            distances = torch.cdist(self.x[j].flatten(0,1), memory).sort().values
            for i, (k, m) in enumerate(GRID):
                z = distances[:, :k].mean(1).reshape(4,4)
                expected = [z[:, :2].flatten().sort(descending=True).values[:m].mean(), z[3,3]]
                np.testing.assert_allclose(actual[j,i], expected, atol=1e-5)

    def test_matches_original(self):
        feat = self.x.permute(0,3,1,2)
        memory = self.x.flatten(0,2)
        query = feat+1
        expected = field_scores(nn_maps(query, memory), self.boxes)
        actual = raw_scores(self.x+1, self.x, self.boxes)
        np.testing.assert_allclose(actual[:,0], expected, atol=1e-5)

    def test_no_other_card(self):
        with self.assertRaises(ValueError):
            raw_scores(self.x, self.x, self.boxes, [0]*5)
