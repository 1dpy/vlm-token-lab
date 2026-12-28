"""Question-specific frame selection from a small, reusable preview bank."""
from dataclasses import dataclass
import re

import numpy as np

from .get_siglip import MODEL
from .studio_io import InvalidMedia

POOL = 36
BUDGET = 8
BACKGROUND = "a frame from a video"


def phrase(question):
    """Strip multiple-choice options. Keep the requested action, never a candidate answer."""
    stem = re.split(r"(?:\n|\s)[A-Da-dＡ][.．、)）]\s*", question, maxsplit=1)[0].strip()
    literal = re.search(r"['“‘「\"](.{2,180})['”’」\"]", stem)
    if literal:
        return literal[1].strip().lower()
    q = re.sub(r"^(?:请问|请|帮我|视频里|视频中|这段视频中|画面里|画面中|请找出|找出|我想看|什么时候|哪一刻|哪一段|哪里)+", "", stem)
    q = re.sub(r"(?:出现了?吗|是什么时候|是在什么时候|在哪一段|在哪一帧|发生在什么时候|在什么时候|什么时候|什么时候出现|的画面|的镜头|出现的时间|[呀吗呢？?。！])+?$", "", q)
    return (q or stem).strip().lower()[:240]


@dataclass
class Bank:
    indices: list
    vectors: np.ndarray
    motion: np.ndarray


def movement(images):
    cells = np.stack([np.asarray(im.resize((24,16)),float) for im in images])
    return np.r_[0.,np.abs(np.diff(cells,axis=0)).mean((1,2,3))]


class Matcher:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel, AutoProcessor
        # Keep the large multilingual embedding table on the CPU. This leaves
        # enough GPU memory for the Qwen decoder on an 8 GiB laptop.
        self.device = device
        self.dtype = torch.float32
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
        self.model = AutoModel.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True, dtype=self.dtype
        ).eval()
        self.model.vision_model.to(device)
        self.background = self.texts([BACKGROUND])[0]

    def texts(self, queries):
        import torch
        with torch.inference_mode():
            ids = self.processor.tokenizer(queries, max_length=64, truncation=True,
                                          padding="max_length", return_tensors="pt").input_ids
            out = self.model.get_text_features(input_ids=ids)
            return torch.nn.functional.normalize(out.float()).cpu().numpy()

    def images(self, previews):
        import torch
        rows = []
        with torch.inference_mode():
            for i in range(0, len(previews), 12):
                pixel = self.processor.image_processor(images=previews[i:i+12],
                                                       return_tensors="pt").pixel_values
                out = self.model.get_image_features(pixel_values=pixel.to(self.device, self.dtype))
                rows.append(torch.nn.functional.normalize(out.float()).cpu().numpy())
        return np.concatenate(rows)

    def choose(self, bank, question):
        q = self.texts([phrase(question)])[0]
        return choose(bank.vectors @ q, bank.motion)


def choose(scores, motion):
    """Track a short action without suppressing all nearby frames."""
    match = np.asarray(scores, dtype=float)
    change = np.asarray(motion, dtype=float)
    if (match.ndim != 1 or match.size < BUDGET or change.shape != match.shape or
            not np.isfinite(match).all() or not np.isfinite(change).all() or (change < 0).any()):
        raise InvalidMedia("关键帧候选不足或评分异常。")
    if np.ptp(match) < 1.e-7:
        return np.linspace(0, len(match)-1, BUDGET).round().astype(int).tolist(), ["时段覆盖"]*BUDGET
    def z(x):
        return (x-x.mean())/(x.std()+1.e-7)
    score = z(match) + .6*z(np.log1p(change))
    score += np.convolve(np.pad(score, 2, mode="edge"), np.ones(5)/5, mode="valid")
    selected = {}
    for part in np.array_split(np.arange(len(score)), 2):
        selected[int(part[np.argmax(score[part])])] = "分段匹配"
    for j in np.argsort(-score, kind="stable"):
        if len(selected)==BUDGET:
            break
        selected.setdefault(int(j), "问题相关")
    keep = sorted(selected)
    return keep, [selected[i] for i in keep]


def quarter_anchors(scores, background, discount=.5, window=.25):
    """Give each quarter an anchor. Spend remaining slots on query-specific peaks."""
    raw = np.asarray(scores, dtype=float)
    base = np.asarray(background, dtype=float)
    if (raw.ndim != 1 or raw.size < BUDGET or base.shape != raw.shape or
            not np.isfinite(raw).all() or not np.isfinite(base).all()):
        raise InvalidMedia("关键帧候选不足或评分异常。")
    contrast = raw - discount*base
    pad = np.pad(contrast, 1, mode="edge")
    smooth = (1-2*window)*contrast + window*(pad[:-2]+pad[2:])
    if np.ptp(smooth) < 1.e-7:
        return np.linspace(0, len(raw)-1, BUDGET).round().astype(int).tolist(), ["时段覆盖"]*BUDGET
    chosen = {}
    for part in np.array_split(np.arange(len(raw)), 4):
        best = int(part[np.argmax(smooth[part])])
        chosen[best] = "分段匹配"
    while len(chosen) < BUDGET:
        gap = np.abs(np.arange(len(raw))[:, None] - list(chosen)).min(axis=1)
        # Penalize immediate duplicates, relaxing the constraint for short clips.
        valid = gap >= (2 if np.any(gap >= 2) else 1)
        best = int(np.argmax(np.where(valid, smooth, -np.inf)))
        chosen[best] = "问题相关"
    picks = sorted(chosen)
    return picks, [chosen[i] for i in picks]
