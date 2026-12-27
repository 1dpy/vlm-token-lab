"""Exact implementation of one_probe.choose on a fixed 8 x 8 x 8 lattice.

The full Gram product is kept for reproducibility. Only the geometry is static.
Every row lists neighbours in original index order, with sentinels at the end.
"""
import numpy as np
import torch
from torch.nn import functional as F
from .evidence import Plan, Settings, contrast


def adjacency():
    grid = np.arange(512).reshape(8, 8, 8)
    padded = np.pad(grid, 1, constant_values=512)
    neighborhoods = np.lib.stride_tricks.sliding_window_view(padded, (3,3,3))
    neighbors = np.delete(neighborhoods.reshape(512, 27), 13, axis=1)
    return np.sort(neighbors, axis=1)


_NEIGHBORS = adjacency()
_VALID = _NEIGHBORS != 512
_DST = np.minimum(_NEIGHBORS, 511)
_SRC = np.arange(512)[:, None]


def choose(visual, attention):
    if visual.ndim != 2 or len(visual) != 512:
        raise ValueError("Expected eight 8 x 8 visual frames")
    cfg = Settings()
    response, score = contrast(attention, np.ones(512), 512)
    z = F.normalize(visual.detach().float(), dim=1)
    gram = (z @ z.T).cpu().numpy()
    if not np.isfinite(gram).all():
        raise ValueError("Non-finite features")
    sim = gram[_SRC, _DST]
    similar = _VALID & (sim >= cfg.similarity)
    gap = np.abs(response[:, None] - response[_DST])
    order = np.argsort(-score, kind="stable")
    anchors = np.argmax(score.reshape(8,64), axis=1) + 64*np.arange(8)
    initial = np.zeros(512, dtype=bool)
    initial[anchors] = True
    initial[order[~initial[order]][:168]] = True
    a, j = np.nonzero(similar & initial[:, None] & ~initial[_DST] & (gap >= cfg.protect_gap))
    b = _DST[a, j]
    utility = sim[a,j] * gap[a,j] * np.sqrt(score[a]*score[b])
    allowance = cfg.max_loss * float(score[initial].sum())
    weakest = initial.copy()
    weakest[anchors] = False
    victims = order[::-1][weakest[order[::-1]]].tolist()
    kept = initial.copy()
    protected = set()
    swaps = []
    for idx in np.argsort(-utility, kind="stable"):
        if len(swaps) >= int(176*cfg.reserve):
            break
        u, v = int(a[idx]), int(b[idx])
        if not kept[u] or u in protected or kept[v]:
            continue
        victim = next((i for i in victims if i!=u and kept[i] and i not in protected), None)
        if victim is None:
            continue
        cost = max(0., float(score[victim]-score[v]))
        if cost <= allowance:
            allowance -= cost
            kept[victim], kept[v] = False, True
            protected.update((u,v))
            swaps.append((u,v,victim))
    enabled = similar & kept[_DST] & (gap <= cfg.merge_gap) & ~kept[:,None]
    values = np.where(enabled, sim, -1.)
    src = np.flatnonzero(enabled.any(axis=1))
    dest = _DST[src, values.argmax(axis=1)[src]]
    links = list(zip(src.tolist(), dest.tolist(), gram[src,dest].tolist()))
    return Plan(np.flatnonzero(kept).tolist(), swaps, links, response, score)
