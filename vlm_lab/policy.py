"""Single-image policies for a 24 x 24 CLIP patch grid."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F

PATCHES = 576


@dataclass(frozen=True)
class Policy:
    depth: int = 4
    mass: float = 0.65
    prior: float = 0.25
    minimum: int = 64
    maximum: int = 320
    similarity: float = 0.65
    mix: float = 0.25

    def __post_init__(self):
        if not (1 <= self.depth < 32 and 0 < self.mass <= 1 and 0 <= self.prior <= 1
                and 1 <= self.minimum <= self.maximum <= PATCHES and 0 <= self.mix <= 1
                and 0 <= self.similarity <= 1):
            raise ValueError("Invalid compression policy")


def norm(x):
    return x.float() / x.float().sum(-1, keepdim=True).clamp_min(1e-12)


def question_score(query, keys, saliency, cfg):
    # Post-RoPE query rows and visible image keys only. Normalize within the image.
    align = (query @ keys.transpose(-1, -2)) * (keys.size(-1) ** -0.5)
    text = align.float().softmax(-1).mean(dim=(0, 1, 2))
    return (1 - cfg.prior) * text + cfg.prior * norm(saliency)


def select(score, cfg, count=None):
    if score.shape != (PATCHES,):
        raise ValueError("Expected 576 scores")
    order = torch.argsort(score, descending=True, stable=True)
    if count is None:
        cdf = norm(score[order]).cumsum(0)
        count = int(((cdf < cfg.mass).sum()+1).clamp(cfg.minimum, cfg.maximum))
    if not 1 <= count <= PATCHES:
        raise ValueError("Invalid budget")
    return order[:count].sort().values


def neighbors(features, kept, threshold):
    idx = torch.arange(PATCHES, device=features.device)
    coord = torch.stack([idx // 24, idx % 24], 1)
    local = (coord[:, None] - coord[kept]).abs().amax(-1) == 1
    local[kept] = False
    z = F.normalize(features.float(), dim=-1)
    sim, dest = (z @ z[kept].T).masked_fill(~local, -2).max(-1)
    return dest, torch.where(sim >= threshold, sim, 0.)


def merge(hidden, features, kept, cfg):
    dest, weight = neighbors(features, kept, cfg.similarity)
    # A small dense assignment matrix avoids unordered GPU scatter additions.
    links = weight.new_zeros(len(kept), PATCHES)
    links[dest, torch.arange(PATCHES, device=weight.device)] = weight
    total = links.sum(1, keepdim=True)
    base = hidden[kept].float()
    pooled = (links @ hidden.float()) / total.clamp_min(1e-8)
    result = torch.where(total > 0, torch.lerp(base, pooled, cfg.mix), base)
    return result.to(hidden.dtype), (weight > 0).sum()


def visionzip(features, saliency, metric, count):
    """Reimplementation after JIA-Lab-research/VisionZip, commit 8f86b55.
    Includes CLS in dominant budget. Return original patch IDs for plotting.
    """
    if not 3 <= count <= PATCHES:
        raise ValueError("VisionZip requires at least 3 tokens")
    context = max(1, round(count / 8))
    main = count - context - 1
    rank = torch.argsort(saliency, descending=True, stable=True)
    dominant = rank[:main].sort().values
    other = rank[main:].sort().values
    stride = len(other) // context
    index = torch.arange(len(other), device=other.device)
    anchor_mask = ((index % stride) == 0) & (index < stride * context)
    # Avoid boolean indexing synchronization in the hot path.
    target = other[::stride][:context]
    source = other[anchor_mask.int().argsort(stable=True)[:len(other)-context]]
    key = F.normalize(metric, dim=-1)
    nearest = (key[source] @ key[target].T).argmax(1)
    links = features.new_zeros(context, len(source))
    links[nearest, torch.arange(len(source), device=source.device)] = 1
    avg = (links @ features[1+source]) / links.sum(1, keepdim=True).clamp_min(1)
    return torch.cat([features[:1], features[1+dominant], features[1+target] + avg]), torch.cat([dominant, target])


def uniform(count, device):
    # A regular grid with row quotas differing by at most one.
    if not 1 <= count <= PATCHES:
        raise ValueError("Invalid budget")
    rows = min(24, round(count ** .5))
    if rows*24 < count:
        rows += 1
    ids = []
    for i in range(rows):
        cols = ((i+1)*count)//rows - (i*count)//rows
        row = int((i+.5)*24/rows)
        ids.extend(row*24 + int((j+.5)*24/cols) for j in range(cols))
    return torch.tensor(ids, device=device)
