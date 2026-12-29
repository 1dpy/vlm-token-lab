"""Encode four of eight video frames, then estimate missing cells from both sides.

The small RGB observations choose anchors and interpolation weights. The language
probe still sees all eight timestamps and performs the question-dependent step.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from PIL import Image, ImageOps
import torch

UNIFORM = (0, 2, 5, 7)
# Four real encodes, including both endpoints. No more than three gaps in a row.
CANDIDATES = tuple((0, a, b, 7) for a, b in combinations(range(1, 7), 2)
                   if max(a, b-a, 7-b) <= 4)
_INDEX = np.arange(8)
_LEFT = np.stack([np.searchsorted(c, _INDEX, side="right")-1 for c in CANDIDATES])
_RIGHT = np.stack([np.searchsorted(c, _INDEX) for c in CANDIDATES])
_LO = np.take_along_axis(np.array(CANDIDATES), _LEFT, axis=1)
_HI = np.take_along_axis(np.array(CANDIDATES), _RIGHT, axis=1)


@dataclass(frozen=True)
class Layout:
    anchors: tuple
    # Rows address the four encoded frames, not positions in the original video.
    left: np.ndarray
    right: np.ndarray
    weight: np.ndarray

    def metadata(self):
        return dict(anchors=list(self.anchors),
                    right_weights=self.weight.round(5).astype(float).tolist())


def preview(frames):
    if len(frames) != 8:
        raise ValueError("Expected eight frames")
    # Match the letterbox and row-major 8x8 connector layout of VideoRunner.
    small = [np.asarray(ImageOps.pad(im.convert("RGB") if im.mode != "RGB" else im,
                           (32, 32), method=Image.Resampling.BILINEAR, color=(128,128,128)))
             for im in frames]
    x = np.stack(small).astype(np.float32) / 255.
    return x.reshape(8, 8, 4, 8, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(8, 64, 48)


def layout(x, times, uniform=False, blend="local"):
    """Fit a regularized convex weight per cell and score all legal layouts.

    For each cell, minimize mean((y-a)-w*(b-a))**2 + lambda*(w-t)**2.
    Here t is chronological position in the interval. A ridge term prevents
    a nearly static cell amplifying single-pixel noise. High-error areas count
    along with the mean, so a small action can justify an extra anchor.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.shape != (8,) or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Expected eight chronological timestamps")
    if x.shape != (8,64,48) or not np.isfinite(x).all():
        raise ValueError("Invalid previews")
    if np.any(np.diff(t) == 0):
        t = _INDEX.astype(float)
    dt = t[_HI]-t[_LO]
    phase = ((t[None]-t[_LO])/np.where(dt > 0, dt, 1.)).astype(np.float32)[:,:,None]
    # Pairwise squared differences let every layout reuse the same 28 comparisons.
    y = x.transpose(1,0,2)
    gram = y @ y.transpose(0,2,1) / x.shape[-1]
    norms = np.diagonal(gram, axis1=1, axis2=2)
    dist = np.maximum(norms[:,:,None]+norms[:,None,:]-2*gram, 0.).transpose(1,2,0)
    a, b, d = dist[_LO,_INDEX], dist[_HI,_INDEX], dist[_LO,_HI]
    ridge = .0025
    cross = (a+d-b)*.5
    w = np.clip((cross+ridge*phase)/(d+ridge), 0., 1.)
    err = np.maximum(a-2*w*cross+w*w*d, 0.) + ridge*(w-phase)**2
    # A short-gap tie breaker gives a deterministic, regular layout on still clips.
    cost = (err.mean(axis=2)+.25*err.max(axis=2)).sum(axis=1)
    cost += 1.e-6*np.sum((_HI-_LO)**2, axis=1)
    k = CANDIDATES.index(UNIFORM) if uniform else int(cost.argmin())
    if blend == "nearest":
        weights = np.broadcast_to((phase[k] > .5).astype(np.float32), (8,64))
    elif blend == "linear":
        weights = np.broadcast_to(phase[k], (8,64))
    elif blend == "local":
        weights = w[k]
    else:
        raise ValueError("Unknown blend")
    return Layout(CANDIDATES[k], _LEFT[k].copy(), _RIGHT[k].copy(), weights.copy())


def restore(encoded, spec):
    if encoded.ndim != 2 or encoded.shape[0] != 256:
        raise ValueError("Expected four 8x8 feature maps")
    maps = encoded.reshape(4,64,-1)
    ends = torch.as_tensor(np.stack([spec.left,spec.right]), device=maps.device)
    w = torch.as_tensor(spec.weight, device=maps.device).unsqueeze(-1)
    left, right = maps[ends[0]].float(), maps[ends[1]].float()
    return torch.lerp(left, right, w).reshape(512,-1).to(encoded.dtype)


def _vision4(net, pixels):
    # Same operations as replay_kernels.vision, with a batch of four images.
    model = net.model
    enc = model.vision_model
    x = enc.embeddings.patch_embedding(pixels).flatten(2).transpose(1,2)
    ids = torch.arange(1024, device=x.device)[None].expand(4,-1)
    x = x + enc.embeddings.position_embedding(ids)
    mask = x.new_zeros((4,1,1024,1024))
    h = enc.encoder(inputs_embeds=x, attention_mask=mask, return_dict=True)[0]
    return model.connector(enc.post_layernorm(h)).reshape(256,-1)


def encode_four(runner, frames, spec):
    images = [frames[i] for i in spec.anchors]
    from .replay_runner import ReplayRunner, normalize_frame
    if not isinstance(runner, ReplayRunner):
        return runner.encode(images)[0]
    samples = np.stack(list(runner.workers.map(normalize_frame, images)))
    pixels = torch.as_tensor(samples, device=runner.device).permute(0,3,1,2).float()/127.5-1.
    pixels = pixels.to(runner.net.dtype).contiguous()
    return runner.replay("vision4", lambda z:_vision4(runner.net,z), pixels)


def encode(runner, frames, times):
    spec = layout(preview(frames), times)
    return restore(encode_four(runner, frames, spec), spec), spec
