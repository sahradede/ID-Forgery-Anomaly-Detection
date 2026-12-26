import unittest

import numpy as np
import pandas as pd
import torch

from src.data.fantasyid_protocol import fantasyid_eval_index
from src.experiments.fantasyid_cv import reduce_fields, rank
from src.experiments.fantasyid_cv_cache import distances, split, FOLDS
from src.experiments.field_grid import GRID, raw_scores


class RotationTests(unittest.TestCase):
    def test_exact_merge(self):
        x = torch.randn(6, 4, 4, 8, generator=torch.Generator().manual_seed(4))
        ids = np.array([0, 0, 1, 2, 3, 4])
        boxes = dict(left=(0, 0, 2, 4), single=(3, 3, 4, 4))
        mask = np.zeros((4, 4), dtype=bool)
        mask[:, :2] = True
        mask[3, 3] = True
        banks = []
        for loc in np.split(np.arange(6), 3):
            memory = x[loc].flatten(0, 2)
            norms = memory.square().sum(1)
            banks.append(np.stack([distances(q[mask], memory, norms,
                                    np.flatnonzero(ids[loc] == card), 16).numpy()
                                   for q, card in zip(x, ids)]))
        actual = reduce_fields(banks, pd.DataFrame({'card': ids}), mask, boxes)
        np.testing.assert_allclose(actual, raw_scores(x, x, boxes, ids), atol=1e-5)

    def test_each_card_once(self):
        df = fantasyid_eval_index()
        held = []
        for i in FOLDS:
            train, val, test = split(df, i)
            self.assertEqual(set(train.label), {0})
            self.assertEqual(set(val.attack), {'none', 'digital_1', 'digital_2'})
            self.assertEqual(set(val.eval_fold), {(i+1) % 5})
            self.assertEqual(train.eval_fold.nunique(), 3)
            held.append(test)
        pooled = pd.concat(held)
        self.assertEqual(len(pooled), 3284)
        self.assertEqual(pooled.image_path.nunique(), len(df))
        self.assertEqual(pooled.card_id.nunique(), 362)
        self.assertEqual(pooled.groupby('card_id').eval_fold.nunique().max(), 1)

    def test_tie_and_excluded_attack(self):
        val = pd.DataFrame(dict(attack=['none','digital_1','digital_2','digital_3'],
                                template=['t']*4, label=[0, 1, 1, 1]))
        for k, m in GRID:
            val[f's{k}_{m}'] = [0, 1, 1, k+m]
            val[f't{k}_{m}'] = .5
        self.assertEqual(rank(val).index[0], 0)
        pd.testing.assert_frame_equal(rank(val), rank(val.iloc[:3]))
