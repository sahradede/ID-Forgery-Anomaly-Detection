"""Grouped five-fold search on SIDTD esp_id. Only the training split selects k and m."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
import torch

from src.data.datasets import sidtd_dataset, SIDTD_EQ_DIR
from src.experiments.field_grid import GRID, raw_scores
from src.models.field_patchcore import field_layout, to_map_boxes
from src.models.patchcore import PatchFeatures, extract

OUT = Path(__file__).resolve().parents[2] / 'results/hpo/sidtd_esp_id'


def dataset(model, split):
    ds = sidtd_dataset(split, doc_types=['esp_id'], genuine_only=split == 'val', jpeg='equal')
    feat = extract(model, ds, torch.device('cpu'), 4, 0).permute(0, 2, 3, 1).contiguous()
    return ds.rows, feat


def fit(rows, features):
    idx = np.flatnonzero(rows.label.to_numpy() == 0)
    ref = features[idx]
    genuine = rows.iloc[idx]
    with Image.open(SIDTD_EQ_DIR / genuine.image_path.iloc[0]) as im:
        boxes = to_map_boxes(field_layout('esp_id', genuine.source), im.size, ref.shape[1:3])
    train = raw_scores(ref, ref, boxes, genuine.source.to_numpy())
    return ref, boxes, train.mean(0), train.std(0) + 1e-8


def predict(params, features):
    ref, boxes, mu, sd = params
    z = (raw_scores(features, ref, boxes) - mu) / sd
    return z.max(2), np.array(list(boxes))[z.argmax(2)]


def metrics(i, y, scores, threshold):
    pos = y == 1
    alarm = scores >= threshold
    tp, fp = int(alarm[pos].sum()), int(alarm[~pos].sum())
    return dict(k=GRID[i][0], m=GRID[i][1], auc=roc_auc_score(y, scores),
                ap=average_precision_score(y, scores), threshold=threshold, tp=tp, fp=fp,
                fn=int(pos.sum())-tp, tn=int((~pos).sum())-fp,
                recall=alarm[pos].mean(), bpcer=alarm[~pos].mean())


def select(rows, features):
    logs = rows[['image_path', 'group', 'label', 'forgery_type']].copy()
    oof = np.full((len(rows), len(GRID)), np.nan)
    for fold, (idx, held) in enumerate(GroupKFold(n_splits=5).split(rows, groups=rows.group)):
        assert not set(rows.group.iloc[idx]) & set(rows.group.iloc[held])
        params = fit(rows.iloc[idx], features[idx])
        oof[held] = predict(params, features[held])[0]
        logs.loc[held, 'fold'] = fold
        print('Inner fold', fold, len(held), flush=True)
    assert np.isfinite(oof).all()
    y = rows.label.to_numpy()
    cv = []
    for i, (k, m) in enumerate(GRID):
        s = oof[:, i]
        logs[f'k{k}_m{m}'] = s
        cv.append(metrics(i, y, s, np.quantile(s[y == 0], .95)))
    logs.to_csv(OUT/'inner_scores.csv', index=False)
    rank = pd.DataFrame(cv).sort_values(['recall','auc','k','m'], ascending=[False,False,True,True])
    rank.to_csv(OUT/'grid.csv', index=False)
    best = int(rank.index[0])
    selection = dict(rule='max OOF recall at 95th genuine percentile, then AUC, then smaller k,m',
                     k=GRID[best][0], m=GRID[best][1])
    (OUT/'selection.json').write_text(json.dumps(selection))
    print(rank.to_string(), flush=True)
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = PatchFeatures().eval()
    train, t = dataset(model, 'train')
    best = select(train, t)
    final = fit(train, t)
    val, v = dataset(model, 'val')
    assert not set(train.group) & set(val.group)
    limits = np.quantile(predict(final, v)[0], .95, axis=0)
    test, x = dataset(model, 'test')
    assert not (set(train.group) | set(val.group)) & set(test.group)
    scores, fields = predict(final, x)
    details = test[['image_path','group','label','field','forgery_type']].copy()
    reports = []
    for tag, i in [('baseline', 0), ('selected', best)]:
        s = scores[:, i]
        details[tag] = s
        details[tag+'_field'] = fields[:, i]
        details[tag+'_alarm'] = s >= limits[i]
        reports.append(dict(model=tag, **metrics(i, details.label.to_numpy(), s, limits[i])))
    details.to_csv(OUT/'test_scores.csv', index=False)
    pd.DataFrame(reports).to_csv(OUT/'test.csv', index=False)
    print(pd.DataFrame(reports).to_string())


if __name__ == '__main__':
    main()
