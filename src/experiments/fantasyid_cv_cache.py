"""Cache the nearest distances by genuine reference fold, never mixing cards."""
from pathlib import Path
import time

import numpy as np
import torch

from src.data.fantasyid_protocol import fantasyid_eval_index, union_layout
from src.experiments.fantasyid_hpo import features, KNOWN, PatchFeatures
from src.experiments.field_grid import K
from src.models.field_patchcore import to_map_boxes

ROOT = Path(__file__).resolve().parents[2] / 'results'
CACHE = ROOT / 'cache/fantasyid_cv'
OUT = ROOT / 'hpo/fantasyid_cv'
FOLDS = range(5)


def split(rows, i):
    v = (i + 1) % 5
    train = rows[(rows.label == 0) & ~rows.eval_fold.isin([i, v])]
    val = rows[(rows.eval_fold == v) & rows.attack.isin(['none', *KNOWN])]
    test = rows[rows.eval_fold == i]
    a, b, c = [set(x.card_id) for x in (train, val, test)]
    assert not (a & b or a & c or b & c)
    return train, val, test


def layout(rows, i, shape):
    train = split(rows, i)[0]
    return to_map_boxes(union_layout(train.image_path), (1, 1), shape)


@torch.no_grad()
def distances(query, memory, norms, same, area):
    chunks = []
    for x in query.float().split(512):
        d = torch.addmm(norms, x, memory.T, alpha=-2)
        d.add_(x.square().sum(1, keepdim=True))
        for j in same:
            d[:, j*area:(j+1)*area] = torch.inf
        chunks.append(d.topk(max(K), largest=False).values.clamp_min_(0).sqrt_())
    return torch.cat(chunks)


def cache_template(model, name, rows):
    # Genuine queries also contribute to leave-one-card-out field statistics.
    real = rows[rows.label == 0]
    ref = features(model, real)
    h, w = ref.shape[1:3]
    mask = torch.zeros(h, w, dtype=torch.bool)
    for i in FOLDS:
        for x, y, r, b in layout(rows, i, (h, w)).values():
            mask[y:b, x:r] = True
    # The union mask only skips unused cells. The field boxes remain fold-specific.
    np.save(CACHE/f'{name}_mask.npy', mask.numpy())
    query_path = CACHE/f'{name}_queries.bin'
    shape = (len(rows), int(mask.sum()), ref.shape[-1])
    query = torch.from_file(str(query_path), shared=True, size=int(np.prod(shape)), dtype=ref.dtype).view(shape)
    query[real.index.to_numpy(copy=True)] = ref[:, mask]
    fake = rows[rows.label == 1]
    for start in range(0, len(fake), 16):
        batch = fake.iloc[start:start+16]
        query[batch.index.to_numpy(copy=True)] = features(model, batch)[:, mask]
    for f in FOLDS:
        bank = real.eval_fold.to_numpy() == f
        memory = ref[bank.copy()].flatten(0, 2).float()
        norms = memory.square().sum(1)
        # Each within-fold list of nine suffices for the global nine.
        result = np.full((len(rows), int(mask.sum()), max(K)), np.inf, dtype='float32')
        for j, row in rows.iterrows():
            if row.label and row.eval_fold == f:
                continue
            if row.label and row.attack not in KNOWN and f == (row.eval_fold + 1) % 5:
                continue
            same = np.flatnonzero(real.card_id.to_numpy()[bank] == row.card_id)
            result[j] = distances(query[j], memory, norms, same, h*w).numpy()
        np.save(CACHE/f'{name}_{f}.npy', result)
        del memory, result
    del query
    query_path.unlink()


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    index = fantasyid_eval_index()
    assert index.groupby('card_id').eval_fold.nunique().max() == 1
    model = PatchFeatures().eval()
    start = time.monotonic()
    for name, rows in index.groupby('template'):
        cache_template(model, name, rows.reset_index(drop=True))
        print(name, round(time.monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    main()
