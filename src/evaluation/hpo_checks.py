"""Verify HPO results and estimate paired differences with fixed calibration thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2] / 'results'


def interval(frame, group):
    """Paired group bootstrap, resampling cards rather than individual views."""
    keys, ids = np.unique(frame[group], return_inverse=True)
    p = np.ones(len(keys)) / len(keys)
    weights = np.random.default_rng(42).multinomial(len(keys), p, size=5000)[:, ids]
    positive = frame.label.to_numpy() == 1
    a, b = weights[:, positive], weights[:, ~positive]
    ok = (a.sum(1) > 0) & (b.sum(1) > 0)
    a, b = a[ok], b[ok]
    a, b = a / a.sum(1, keepdims=True), b / b.sum(1, keepdims=True)

    def stat(tag):
        s = frame[tag].to_numpy()
        alarm = frame[tag+'_alarm'].to_numpy()
        diff = s[positive, None] - s[None, ~positive]
        auc = ((a @ ((diff > 0) + .5*(diff == 0))) * b).sum(1)
        return np.array([auc, a @ alarm[positive], b @ alarm[~positive]])

    delta = stat('selected') - stat('baseline')
    return np.quantile(delta, [.025, .975], axis=1)


def verify_choice(folder):
    table = pd.read_csv(folder/'grid.csv')
    ordered = table.sort_values(['recall', 'auc', 'k', 'm'], ascending=[False, False, True, True])
    assert len(table) == len(table.drop_duplicates(['k', 'm'])) == 12
    assert table.equals(ordered)
    config = json.loads((folder/'selection.json').read_text())
    assert (config['k'], config['m']) == (table.k.iloc[0], table.m.iloc[0])
    return config['k'], config['m']


def check_sidtd(folder):
    k, m = verify_choice(folder)
    inner = pd.read_csv(folder/'inner_scores.csv')
    assert inner.groupby('group').fold.nunique().eq(1).all()
    assert inner.fold.nunique() == 5 and inner.image_path.nunique() == len(inner) == 153
    report = pd.read_csv(folder/'test.csv').set_index('model')
    assert tuple(report.loc['selected', ['k', 'm']]) == (k, m)
    t = pd.read_csv(folder/'test_scores.csv')
    assert not set(t.group) & set(inner.group)
    assert t.image_path.nunique() == len(t) == 47
    forged = t[t.label == 1]
    for key in ['baseline', 'selected']:
        np.testing.assert_allclose(report.loc[key, 'auc'], roc_auc_score(t.label, t[key]))
        print(key, 'field hits', (forged[key+'_field'] == forged.field).sum(), '/', len(forged))
    ref = ROOT/'field_patchcore/all_fields_eq/test_scores.csv'
    if ref.exists():
        d = t.merge(pd.read_csv(ref), on='image_path', validate='1:1')
        assert len(d) == len(t) == 47
        print('Max absolute baseline error', abs(d.baseline-d.score).max())
        np.testing.assert_allclose(d.baseline, d.score, atol=.001)
        assert roc_auc_score(d.label_x, d.score) == roc_auc_score(d.label_x, d.baseline)
    else:
        print('No archived SIDTD scores. Skipping historical comparison.')
    print(t.groupby('forgery_type')[['baseline_alarm','selected_alarm']].sum())
    print('Different decisions', (t.baseline_alarm != t.selected_alarm).sum())
    print(interval(t, 'group'))


def check_fantasy(folder):
    val = pd.concat([pd.read_csv(path) for path in sorted(folder.glob('*_val.csv'))])
    test = pd.concat([pd.read_csv(path) for path in sorted(folder.glob('*_test.csv'))])
    assert val.eval_fold.eq(1).all() and test.eval_fold.eq(0).all()
    assert set(val.attack) == {'none', 'digital_1', 'digital_2'}
    assert test.image_path.nunique() == len(test) == 735
    assert not set(val.card_id) & set(test.card_id)
    assert val.template.nunique() == test.template.nunique() == 13
    from src.data.fantasyid_protocol import read_regions, fantasyid_eval_index
    index = fantasyid_eval_index()
    train = index[(index.label == 0) & index.fold.isin([2, 3, 4])]
    assert len(train) == 531 and not set(train.card_id) & (set(val.card_id) | set(test.card_id))
    assert val.image_path.nunique() == len(val) == 465
    k, m = verify_choice(folder)
    report = pd.read_csv(folder/'test.csv').set_index(['model', 'attack'])
    hits = []
    for key, setting in [('baseline', '1_1'), ('selected', f'{k}_{m}')]:
        q = val[val.label == 0].groupby('template')['s'+setting].quantile(.95)
        np.testing.assert_allclose(test.template.map(q), test[key+'_limit'])
        test[key+'_alarm'] = test[key] >= test[key+'_limit']
    print('All captures, each counted once')
    print(test.groupby('label')[['baseline_alarm', 'selected_alarm']].sum())
    print(interval(test, 'card_id'))
    for attack in sorted(set(test.attack) - {'none'}):
        forged = test[test.attack == attack]
        real = test[(test.label == 0) & test.template.isin(forged.template)]
        frame = pd.concat([real, forged])
        altered = [read_regions(p)[1] for p in forged.image_path]
        for key in ['baseline', 'selected']:
            row = report.loc[(key, attack)]
            np.testing.assert_allclose(row.auc, roc_auc_score(frame.label, frame[key]))
            assert row.tp == forged[key+'_alarm'].sum() and row.fp == real[key+'_alarm'].sum()
            count = sum(field in truth for field, truth in zip(forged[key+'_field'], altered))
            hits.append(dict(attack=attack, model=key, hits=count, forged=len(forged),
                             field_hit_rate=count/len(forged)))
        print(attack, 'cards', frame.card_id.nunique())
        print(interval(frame, 'card_id'))
    pd.DataFrame(hits).to_csv(folder/'field_hits.csv', index=False)
    print(pd.DataFrame(hits).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['sidtd','fantasyid'])
    args = parser.parse_args()
    print('Paired 95% intervals for selected minus baseline (AUROC, recall, BPCER)')
    if args.dataset == 'sidtd':
        check_sidtd(ROOT/'hpo/sidtd_esp_id')
    else:
        check_fantasy(ROOT/'hpo/fantasyid_384x576')
