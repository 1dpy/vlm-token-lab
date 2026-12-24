"""One image, one regular patch grid. All public indices are in raster order."""

from dataclasses import dataclass
import torch
from torch import Tensor
from torch.nn import functional as F


def select(scores: Tensor, *, count: int | None = None, mass: float = 0.65) -> Tensor:
    """Retain a fixed count, or the shortest prefix covering a share of attention."""
    if scores.ndim != 1 or not scores.numel():
        raise ValueError("expected a non-empty vector")
    s = scores.float()
    if not torch.isfinite(s).all() or (s < 0).any() or s.sum() <= 0:
        raise ValueError("scores must be finite, nonnegative and have positive sum")
    order = torch.argsort(s, descending=True, stable=True)
    if count is None:
        if not 0 < mass <= 1:
            raise ValueError("mass must be in (0, 1]")
        prefix = s[order].cumsum(0)
        count = int(torch.searchsorted(prefix, prefix[-1] * mass).item()) + 1
    if type(count) is not int or not 1 <= count <= s.numel():
        raise ValueError("invalid count")
    return order[:count].sort().values


@dataclass
class Fusion:
    features: Tensor
    # For each original token, index of its retained representative, or -1 if dropped.
    owner: Tensor


def fuse(features: Tensor, keep: Tensor, *, grid: tuple[int, int],
         threshold: float = 0.8, radius: int = 1) -> Fusion:
    """Merge similar neighbors into anchors. Anchors have unit weight.

    Reference implementation for small grids. Pairwise matching requires O(NK) memory.
    Distance is Chebyshev distance on the original grid. Similarity ties go to
    the first anchor in raster order. Each omitted token votes at most once.
    """
    h, w = grid
    if h <= 0 or w <= 0 or features.ndim != 2 or h * w != features.shape[0]:
        raise ValueError("features must be [height * width, hidden_size]")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("expected finite floating-point features")
    if keep.ndim != 1 or keep.dtype != torch.long or not keep.numel():
        raise ValueError("keep must be a non-empty vector of long indices")
    if keep.device != features.device or not 0 <= threshold <= 1 or radius < 0:
        raise ValueError("invalid device, threshold or radius")
    if keep[0] < 0 or keep[-1] >= h * w or (keep[1:] <= keep[:-1]).any():
        raise ValueError("keep must contain sorted unique in-bounds positions")

    ids = torch.arange(h * w, device=features.device)
    pos = torch.stack([ids // w, ids % w], dim=1)
    owner = torch.full_like(ids, -1)
    owner[keep] = keep
    omitted = ids[owner < 0]
    if not omitted.numel():
        return Fusion(features.clone(), owner)
    local = (pos[omitted, None] - pos[keep]).abs().amax(dim=-1) <= radius
    x = features.float()
    unit = F.normalize(x, dim=-1)
    sim = (unit[omitted] @ unit[keep].T).clamp(-1, 1)
    best, target = sim.masked_fill(~local, -1).max(dim=-1)
    valid = (best >= threshold) & (best > 0)
    owner[omitted[valid]] = keep[target[valid]]
    weights = F.one_hot(target, num_classes=keep.numel()).float()
    weights *= (valid * best)[:, None]
    out = (x[keep] + weights.T @ x[omitted]) / (1 + weights.sum(dim=0)[:, None])
    return Fusion(out.to(features.dtype), owner)


def shorten(ids: Tensor, image_id: int, keep: Tensor, n: int) -> Tensor:
    """Shorten a single unpadded prompt while preserving all non-image tokens."""
    if ids.ndim != 1 or (ids == image_id).sum() != n:
        raise ValueError("image slots do not match the feature count")
    mask = ids != image_id
    slots = (~mask).nonzero().flatten()
    if keep.ndim != 1 or keep.dtype != torch.long or not keep.numel() or (
        keep[0] < 0 or keep[-1] >= n or (keep[1:] <= keep[:-1]).any()
    ):
        raise ValueError("expected sorted unique image indices")
    mask[slots[keep]] = True
    return ids[mask]
