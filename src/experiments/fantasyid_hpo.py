"""FantasyID grouped holdout. See docs/decisions.md, 2026-12-26."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.data.datasets import FANTASY_EQ_DIR
from src.data.fantasyid_protocol import fantasyid_eval_index, union_layout, ATTACK_GROUPS
from src.models.field_patchcore import to_map_boxes
from src.models.field_patchcore_fantasyid import extract_half
from src.models.patchcore import PatchFeatures
from src.experiments.field_grid import GRID, raw_scores

OUT = Path(__file__).resolve().parents[2] / 'results/hpo/fantasyid_384x576'
KNOWN = ['digital_1', 'digital_2']
COLS = ['image_path', 'template', 'card_id', 'attack', 'eval_fold', 'label']


def features(model, rows):
    x = extract_half(model, rows, FANTASY_EQ_DIR, torch.device('cpu'), 4, 0, (384, 576))
    return x.permute(0, 2, 3, 1).contiguous()


def score(rows, model, ref, boxes, mean, std):
    z = (raw_scores(features(model, rows), ref, boxes) - mean) / std
    return z.max(2), np.asarray(list(boxes))[z.argmax(2)]


def summarize(part, attacks, key, tau):
    result = []
    for attack in attacks:
        fake = part[part.attack == attack]
        real = part[(part.label == 0) & part.template.isin(fake.template)]
        both = pd.concat([real, fake])
        tp = int((fake[key] >= fake[tau]).sum())
        fp = int((real[key] >= real[tau]).sum())
        result.append(dict(attack=attack, auc=roc_auc_score(both.label, both[key]),
                           tp=tp, forged=len(fake), fp=fp, genuine=len(real),
                           recall=tp/len(fake), bpcer=fp/len(real), apcer=1-tp/len(fake)))
    return pd.DataFrame(result)


def tune(model, name, rows):
    train = rows[(rows.label == 0) & rows.fold.isin([2, 3, 4])]
    val = rows[(rows.eval_fold == 1) & rows.attack.isin(['none', *KNOWN])]
    ref = features(model, train)
    boxes = to_map_boxes(union_layout(train.image_path), (1, 1), ref.shape[1:3])
    fs = raw_scores(ref, ref, boxes, train.card_id.to_numpy())
    mean, std = fs.mean(0), fs.std(0) + 1e-8
    scores, _ = score(val, model, ref, boxes, mean, std)
    limits = np.quantile(scores[val.label.to_numpy() == 0], .95, axis=0)
    meta = dict(boxes=boxes, mean=mean.tolist(), std=std.tolist(), thresholds=limits.tolist())
    (OUT/f'{name}.json').write_text(json.dumps(meta))
    frame = val[COLS].copy()
    for i, (k, m) in enumerate(GRID):
        frame[f's{k}_{m}'] = scores[:, i]
        frame[f't{k}_{m}'] = limits[i]
    frame.to_csv(OUT/f'{name}_val.csv', index=False)


def select(val):
    grid = []
    for k, m in GRID:
        metrics = summarize(val, KNOWN, f's{k}_{m}', f't{k}_{m}')
        grid.append(dict(k=k, m=m, recall=metrics.recall.mean(), auc=metrics.auc.mean(),
                         bpcer=metrics.bpcer.mean(), tp=int(metrics.tp.sum())))
    ranking = pd.DataFrame(grid).sort_values(['recall','auc','k','m'], ascending=[False,False,True,True])
    ranking.to_csv(OUT/'grid.csv', index=False)
    best = int(ranking.index[0])
    (OUT/'selection.json').write_text(json.dumps(dict(zip(('k','m'), GRID[best]))))
    print(ranking.to_string(), flush=True)
    return best


def test(model, name, rows, best):
    meta = json.loads((OUT/f'{name}.json').read_text())
    ref = features(model, rows[(rows.label == 0) & rows.fold.isin([2, 3, 4])])
    held = rows[rows.eval_fold == 0]
    scores, fields = score(held, model, ref, meta['boxes'], np.array(meta['mean']), np.array(meta['std']))
    frame = held[COLS].copy()
    for key, i in [('baseline', 0), ('selected', best)]:
        frame[key] = scores[:, i]
        frame[key+'_field'] = fields[:, i]
        frame[key+'_limit'] = meta['thresholds'][i]
    frame.to_csv(OUT/f'{name}_test.csv', index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    start = time.monotonic()
    model = PatchFeatures().eval()
    index = fantasyid_eval_index()
    assert index.groupby('card_id').eval_fold.nunique().max() == 1
    groups = list(index.groupby('template'))
    for name, rows in groups:
        tune(model, name, rows)
        print('validation', name, round(time.monotonic()-start, 1), flush=True)
    val = pd.concat([pd.read_csv(OUT/f'{n}_val.csv') for n, _ in groups])
    best = select(val)
    for name, rows in groups:
        test(model, name, rows, best)
        print('test', name, round(time.monotonic()-start, 1), flush=True)
    held = pd.concat([pd.read_csv(OUT/f'{n}_test.csv') for n, _ in groups])
    assert len(held) == held.image_path.nunique() == (index.eval_fold == 0).sum()
    results = pd.concat([summarize(held, ATTACK_GROUPS, key, key+'_limit').assign(model=key)
                        for key in ('baseline','selected')])
    results.to_csv(OUT/'test.csv', index=False)
    print(results.to_string(), flush=True)


if __name__ == '__main__':
    main()
