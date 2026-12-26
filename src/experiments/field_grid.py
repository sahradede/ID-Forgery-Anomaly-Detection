"""Shared exact k-nearest-neighbour and top-m field grid for Field-aware PatchCore."""
from itertools import product

import numpy as np
import torch

K = (1, 3, 5, 9)
M = (1, 3, 5)
GRID = list(product(K, M))


@torch.no_grad()
def raw_scores(features, reference, boxes, owners=None):
    """Return [image, setting, field]. Both input tensors use NHWC layout.

    If owners is set, features are the reference images in the same order.
    Mask every capture of that card, keeping all patches from other cards.
    """
    n, h, w, _ = reference.shape
    mask = torch.zeros(h, w, dtype=torch.bool)
    for x, y, r, b in boxes.values():
        mask[y:b, x:r] = True
    # Query only field cells. References still span the entire template.
    memory = reference.flatten(0, 2).float()
    norms = memory.square().sum(1)
    if owners is not None:
        assert len(features) == len(owners) == n
        owners = np.asarray(owners)
    result = []
    for j, image in enumerate(features):
        chunks = []
        for query in image[mask].float().split(384):
            d = torch.addmm(norms, query, memory.T, alpha=-2)
            d.add_(query.square().sum(1, keepdim=True))
            if owners is not None:
                for i in np.flatnonzero(owners == owners[j]):
                    d[:, i*h*w:(i+1)*h*w] = torch.inf
            chunks.append(d.topk(max(K), largest=False).values.clamp_min_(0).sqrt_())
        nearest = torch.cat(chunks)
        if not torch.isfinite(nearest).all():
            raise ValueError("Insufficient finite neighbours after card exclusion")
        maps = torch.zeros(len(K), h, w)
        maps[:, mask] = torch.stack([nearest[:, :k].mean(1) for k in K])
        fields = []
        for x, y, r, b in boxes.values():
            values = maps[:, y:b, x:r].flatten(1)
            top = values.topk(min(max(M), values.shape[1])).values
            fields.append(torch.stack([top[:, :m].mean(1) for m in M], 1).flatten())
        result.append(torch.stack(fields, 1))
    return torch.stack(result).numpy().astype(float)
