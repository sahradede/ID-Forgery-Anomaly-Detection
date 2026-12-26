"""Five outer folds, one rotating validation fold within each training split."""
import json

import numpy as np
import pandas as pd
import torch

from src.experiments.fantasyid_cv_cache import CACHE, OUT, FOLDS, layout, split
from src.experiments.field_grid import K, M, GRID
from src.experiments.fantasyid_hpo import COLS, KNOWN, summarize
from src.data.fantasyid_protocol import fantasyid_eval_index


def reduce_fields(banks, rows, mask, boxes):
    """Exact kNN on the union of allowed banks, with the original top-m pooling."""
    out = []
    for start in range(0, len(rows), 16):
        ids = rows.index[start:start+16].to_numpy()
        union = torch.from_numpy(np.concatenate([a[ids] for a in banks], axis=2))
        nearest = union.topk(max(K), largest=False).values
        assert torch.isfinite(nearest).all()
        maps = torch.zeros(len(ids), len(K), *mask.shape)
        maps[:, :, mask] = torch.stack([nearest[:, :, :k].mean(2) for k in K], 1)
        scores = []
        for x, y, r, b in boxes.values():
            field = maps[:, :, y:b, x:r].flatten(2)
            top = field.topk(min(max(M), field.shape[2])).values
            scores.append(torch.stack([top[:, :, :m].mean(2) for m in M], 2).flatten(1))
        out.append(torch.stack(scores, 2))
    return torch.cat(out).numpy().astype(float)


def inputs(name, rows, i):
    mask = np.load(CACHE/f'{name}_mask.npy')
    boxes = layout(rows, i, mask.shape)
    banks = [np.load(CACHE/f'{name}_{f}.npy', mmap_mode='r')
             for f in FOLDS if f not in (i, (i+1) % 5)]
    return banks, mask, boxes


def validation(name, rows, i):
    train, val, _ = split(rows, i)
    banks, mask, boxes = inputs(name, rows, i)
    fs = reduce_fields(banks, train, mask, boxes)
    mu, sd = fs.mean(0), fs.std(0) + 1e-8
    s = ((reduce_fields(banks, val, mask, boxes)-mu)/sd).max(2)
    limit = np.quantile(s[val.label.to_numpy() == 0], .95, axis=0)
    frame = val[COLS].copy()
    for j, (k, m) in enumerate(GRID):
        frame[f's{k}_{m}'] = s[:, j]
        frame[f't{k}_{m}'] = limit[j]
    return frame, dict(mean=mu.tolist(), std=sd.tolist(), thresholds=limit.tolist(), boxes=boxes)


def rank(val):
    candidates = []
    for k, m in GRID:
        a = summarize(val, KNOWN, f's{k}_{m}', f't{k}_{m}')
        candidates.append(dict(k=k, m=m, recall=a.recall.mean(), auc=a.auc.mean(),
                               tp=int(a.tp.sum()), bpcer=a.bpcer.mean()))
    return pd.DataFrame(candidates).sort_values(['recall','auc','k','m'],
                                                ascending=[False,False,True,True])


def evaluate(name, rows, i, params, best):
    held = split(rows, i)[2]
    banks, mask, boxes = inputs(name, rows, i)
    fs = reduce_fields(banks, held, mask, boxes)
    frame = held[COLS].copy()
    for key, j in [('baseline', 0), ('selected', best)]:
        z = (fs[:, j]-params['mean'][j])/params['std'][j]
        frame[key] = z.max(1)
        frame[key+'_field'] = np.asarray(list(boxes))[z.argmax(1)]
        frame[key+'_limit'] = params['thresholds'][j]
        frame[key+'_alarm'] = frame[key] >= frame[key+'_limit']
    return frame


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    index = fantasyid_eval_index()
    groups = [(n, rows.reset_index(drop=True)) for n, rows in index.groupby('template')]
    for i in FOLDS:
        frames, params = [], {}
        for name, rows in groups:
            frame, params[name] = validation(name, rows, i)
            frames.append(frame)
        val = pd.concat(frames)
        val.to_csv(OUT/f'val_{i}.csv', index=False)
        table = rank(val)
        best = int(table.index[0])
        table.to_csv(OUT/f'grid_{i}.csv', index=False)
        config = dict(k=GRID[best][0], m=GRID[best][1], templates=params)
        (OUT/f'selection_{i}.json').write_text(json.dumps(config))
        print('locked', i, GRID[best], len(val), flush=True)
        held = pd.concat([evaluate(n, rows, i, params[n], best) for n, rows in groups])
        held.to_csv(OUT/f'test_{i}.csv', index=False)
        print('held out', i, len(held), flush=True)


if __name__ == '__main__':
    main()
