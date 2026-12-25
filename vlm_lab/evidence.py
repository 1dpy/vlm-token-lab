"""Question-response contrast for protecting lookalikes under a fixed budget.

One grid per frame. Selection ignores labels and uses only visual vectors and
two distributions over their positions. Candidate pairs are local in space/time.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Settings:
    mass: float = .60
    similarity: float = .60
    reserve: float = .15
    protect_gap: float = .85
    merge_gap: float = .30
    mix: float = .25
    max_loss: float = .01

    def __post_init__(self):
        if not (0 < self.mass <= 1 and 0 < self.similarity <= 1 and
                0 <= self.reserve <= .5 and 0 <= self.merge_gap < self.protect_gap
                and 0 <= self.mix <= 1 and 0 <= self.max_loss <= 1):
            raise ValueError("Invalid pairing or fusion settings")


@dataclass
class Plan:
    kept: list
    # (original anchor, rescued neighbor, evicted low-score slot)
    swaps: list
    # (omitted source, selected destination, similarity)
    links: list
    response: np.ndarray
    score: np.ndarray


def distribution(x, n):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (n,) or not np.isfinite(x).all() or x.min() < 0 or x.sum() <= 0:
        raise ValueError("Expected a nonzero finite visual attention vector")
    return x / x.sum()


def contrast(question, neutral, n):
    p, b = distribution(question, n), distribution(neutral, n)
    # Scale the floor with the number of visual tokens so that small noisy
    # probabilities cannot dominate merely because the reference is tiny.
    eps = .10/n
    gap = np.log((p + eps)/(b + eps))
    center = np.median(gap)
    scale = max(.05, 1.4826*np.median(np.abs(gap-center)))
    response = np.clip((gap-center)/scale, -3, 3)
    # Both relative lift and absolute question mass matter.
    adjusted = np.sqrt(p)*np.exp(.5*response)
    return response, adjusted/adjusted.sum()


def make_plan(visual, question, neutral, grid, cfg=Settings(), budget=None,
              pairs=True, fuse=True, temporal=True, per_frame=False, reverse=None):
    """Optionally pool evidence from the same frames read backwards.

    reverse contains (question attention, neutral attention) in reverse scan
    order. Align the frame axis before pooling. Either scan can veto a merge.
    A caller can use a common fixed budget to isolate the choice of locations.
    """
    frames, rows, cols = grid
    cells = rows*cols
    n = frames*cells
    if min(grid) < 1 or visual.ndim != 2 or visual.size(0) != n:
        raise ValueError("Features do not match the video grid")
    response, score = contrast(question, neutral, n)
    if reverse is not None:
        alt, weight = contrast(*reverse, n)
        alt = alt.reshape(frames, cells)[::-1].reshape(-1)
        score = .5 * (score + weight.reshape(frames, cells)[::-1].reshape(-1))
    order = np.argsort(-score, kind="stable")
    if budget is None:
        budget = int(np.clip(1+np.searchsorted(np.cumsum(score[order]), cfg.mass),
                             max(frames, n//6), max(frames, 2*n//3)))
    if not frames <= budget <= n:
        raise ValueError("At least one token per frame is required")
    timeline, y, x = np.unravel_index(np.arange(n), grid)
    grouped = [order[timeline[order] == t] for t in range(frames)]
    anchors = {int(g[0]) for g in grouped}
    if per_frame:
        kept = {int(i) for t, g in enumerate(grouped)
                for i in g[:budget//frames + int(t < budget % frames)]}
    else:
        kept = anchors.copy()
        for i in order:
            if len(kept) == budget:
                break
            kept.add(int(i))
    if not fuse and (not pairs or per_frame or not cfg.reserve):
        return Plan(sorted(kept), [], [], response, score)
    z = F.normalize(visual.detach().float(), dim=1)
    similarity = (z @ z.T).cpu().numpy()
    if not np.isfinite(similarity).all():
        raise ValueError("Non-finite features")
    dt = np.abs(timeline[:, None]-timeline)
    dxy = np.maximum(np.abs(y[:, None]-y), np.abs(x[:, None]-x))
    local = ((dt == 0) & (dxy == 1)) | (temporal & (dt == 1) & (dxy <= 1))
    similar = local & (similarity >= cfg.similarity)
    diff = np.abs(response[:, None]-response)
    if reverse is not None:
        diff = np.maximum(diff, np.abs(alt[:, None]-alt))
    swaps, links = [], []
    if pairs and not per_frame and cfg.reserve:
        initial = np.zeros(n, dtype=bool)
        initial[list(kept)] = True
        priority = similar & initial[:, None] & ~initial[None, :] & (diff >= cfg.protect_gap)
        a, b = np.nonzero(priority)
        # Candidate utility is high for a visually similar but divergent
        # neighbor of an already important anchor. Each endpoint is used once.
        utility = similarity[a, b]*diff[a, b]*np.sqrt(score[a]*score[b])
        protected = set()
        allowance = cfg.max_loss * float(score[sorted(kept)].sum())
        weakest = [int(i) for i in order[::-1] if i in kept and i not in anchors]
        for idx in np.argsort(-utility, kind="stable"):
            if len(swaps) >= int(budget*cfg.reserve):
                break
            u, v = int(a[idx]), int(b[idx])
            if u not in kept or u in protected or v in kept:
                continue
            victim = next((i for i in weakest if i != u and i in kept and i not in protected), None)
            if victim is None:
                continue
            cost = max(0., float(score[victim]-score[v]))
            if cost > allowance:
                continue
            allowance -= cost
            kept.remove(victim)
            kept.add(v)
            protected.update((u, v))
            swaps.append((u, v, victim))
    selected = sorted(kept)
    if fuse:
        permitted = similar[:, selected] & (diff[:, selected] <= cfg.merge_gap)
        value = np.where(permitted, similarity[:, selected], -1.)
        for src, dest in enumerate(value.argmax(1)):
            if src not in kept and value[src, dest] > 0:
                links.append((src, selected[dest], float(value[src, dest])))
    return Plan(selected, swaps, links, response, score)


def apply_plan(visual, plan, cfg=Settings()):
    kept = torch.tensor(plan.kept, device=visual.device, dtype=torch.long)
    base = visual[kept]
    if not plan.links:
        return base
    slots = {v:i for i, v in enumerate(plan.kept)}
    weights = np.zeros((len(plan.kept), len(visual)), dtype=np.float32)
    for src, dest, weight in plan.links:
        weights[slots[dest], src] = weight
    mat = torch.from_numpy(weights).to(visual.device)
    total = mat.sum(dim=1, keepdim=True)
    pooled = (mat @ visual.float())/total.clamp_min(1e-8)
    mixed = torch.lerp(base.float(), pooled, cfg.mix).to(visual.dtype)
    return torch.where(total > 0, mixed, base)
