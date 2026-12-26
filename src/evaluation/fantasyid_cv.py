"""Check saved outer predictions and report paired image-level results."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from src.data.fantasyid_protocol import ATTACK_GROUPS, fantasyid_eval_index, read_regions
from src.evaluation.hpo_checks import interval
from src.experiments.fantasyid_cv import OUT, FOLDS, split, rank, GRID
from src.experiments.fantasyid_hpo import OUT as PILOT, COLS


def check(index, i):
    train, val, test = split(index, i)
    v = pd.read_csv(OUT/f'val_{i}.csv')
    t = pd.read_csv(OUT/f'test_{i}.csv')
    for data, original in [(v, val), (t, test)]:
        assert data.image_path.is_unique
        pd.testing.assert_frame_equal(data[COLS].sort_values('image_path').reset_index(drop=True),
                                      original[COLS].sort_values('image_path').reset_index(drop=True))
    saved = json.loads((OUT/f'selection_{i}.json').read_text())
    best = (saved['k'], saved['m'])
    assert best == GRID[int(rank(v).index[0])]
    for key, (k, m) in [('baseline', (1,1)), ('selected', best)]:
        q = v[v.label == 0].groupby('template')[f's{k}_{m}'].quantile(.95)
        np.testing.assert_allclose(t.template.map(q), t[key+'_limit'])
        assert (t[key+'_alarm'] == (t[key] >= t[key+'_limit'])).all()
    print(i, 'train, val, test', len(train), len(v), len(t), 'selected', best)
    return t


def report(data, scope, attack, intervals):
    if attack != 'all':
        forged = data[data.attack == attack]
        real = data[(data.label == 0) & data.template.isin(forged.template)]
        data = pd.concat([real, forged])
    y = data.label == 1
    rows = []
    for key in ('baseline', 'selected'):
        alarm = data[key+'_alarm']
        tp, fp = int(alarm[y].sum()), int(alarm[~y].sum())
        rows.append(dict(scope=scope, attack=attack, model=key, cards=data.card_id.nunique(),
                         auc=roc_auc_score(y, data[key]), ap=average_precision_score(y, data[key]),
                         tp=tp, forged=int(y.sum()), fp=fp, genuine=int((~y).sum()),
                         recall=alarm[y].mean(), bpcer=alarm[~y].mean(),
                         hits=int(data.loc[y, key+'_hit'].sum())))
    if scope in ('pooled', 'new'):
        low, high = interval(data, 'card_id')
        for j, metric in enumerate(['auc','recall','bpcer']):
            intervals.append(dict(scope=scope, attack=attack, metric=metric,
                                  delta=rows[1][metric]-rows[0][metric], low=low[j], high=high[j]))
    return rows


def main():
    index = fantasyid_eval_index()
    t = pd.concat([check(index, i) for i in FOLDS], ignore_index=True)
    assert t.image_path.nunique() == len(index) == len(t) == 3284
    assert t.groupby('card_id').eval_fold.nunique().max() == 1
    assert t.card_id.nunique() == 362
    if (PILOT/'test.csv').exists():
        old = pd.concat([pd.read_csv(p) for p in PILOT.glob('*_test.csv')])
        d = t[t.eval_fold == 0].merge(old, on='image_path', validate='1:1', suffixes=('', '_old'))
        assert len(d) == 735
        for key in ('baseline','selected'):
            print(key, 'pilot maximum score difference', abs(d[key]-d[key+'_old']).max(),
                  'alarm differences', (d[key+'_alarm'] != (d[key+'_old'] >= d[key+'_limit_old'])).sum())
    altered = [read_regions(p)[1] if y else set() for p, y in zip(t.image_path, t.label)]
    for key in ['baseline','selected']:
        t[key+'_hit'] = [field in truth for field, truth in zip(t[key+'_field'], altered)]
    rows, intervals = [], []
    for scope, data in [('pooled', t), ('new', t[t.eval_fold != 0]), *t.groupby('eval_fold')]:
        for attack in ['all', *ATTACK_GROUPS]:
            rows.extend(report(data, scope, attack, intervals))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(intervals).to_csv(OUT/'paired.csv', index=False)
    print(result[(result.attack == 'all') | (result.scope == 'pooled')].to_string(index=False))


if __name__ == '__main__':
    main()
