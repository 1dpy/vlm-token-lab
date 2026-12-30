"""R28. Reuse the five-layer question probe and preserve sparse original coordinates."""
import numpy as np
import torch
from torch.nn import functional as F

K = 176
TILES = np.arange(512).reshape(8, 4, 2, 4, 2).transpose(0, 1, 3, 2, 4).reshape(8, 16, 4)
UNIFORM = np.floor((np.arange(K) + .5) * 512 / K).astype(int).tolist()
CANDIDATES = ("region", "pair")


def relevance(words):
    """Each question word votes by its probability lift, bounded and normalized per word."""
    x = np.asarray(words, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 512 or not len(x) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Expected nonnegative attention weights on an 8 x 8 x 8 grid")
    scale = x.mean(axis=1, keepdims=True)
    if np.any(scale <= 0):
        raise ValueError("Empty word attention")
    votes = np.log1p(x / scale)
    return .5 * (votes.mean(axis=0) + votes.max(axis=0))


def positions(score, mode, change=None):
    """Start with 128 local anchors, fill 48 slots by response, keep scan order."""
    score = np.asarray(score)
    if score.shape != (512,) or not np.isfinite(score).all() or score.min() < 0:
        raise ValueError("Bad relevance")
    if mode == "region":
        tiles = TILES.reshape(128, 4)
        anchors = tiles[np.arange(128), score[tiles].argmax(axis=1)]
    elif mode == "pair":
        # Eight corresponding cells per tile pair. The two anchors share the same x,y.
        d = np.asarray(change)
        if d.shape != (4, 64) or not np.isfinite(d).all() or d.min() < 0 or d.max() > 2:
            raise ValueError("Expected a cosine distance per paired location")
        start = TILES[::2].reshape(64, 4)
        first = score[start]
        second = score[start + 64]
        motion = d.reshape(-1)[start // 128 * 64 + start % 64]
        utility = (first + second) * (1. + motion)
        chosen = start[np.arange(64), utility.argmax(axis=1)]
        anchors = np.r_[chosen, chosen + 64]
    else:
        raise ValueError("Unknown retention mode")
    used = np.zeros(512, dtype=bool)
    used[anchors] = True
    other = np.flatnonzero(~used)
    used[other[np.argsort(-score[other], kind="stable")[:K - 128]]] = True
    return np.flatnonzero(used).tolist()


def motion(visual):
    z = F.normalize(visual.float(), dim=-1).reshape(8, 64, -1)
    return (1 - (z[::2] * z[1::2]).sum(-1)).clamp(0, 2).cpu().numpy()


def attend(net, x, cols, span, word_count):
    """Match the old pooled probe and also expose a question-stem-only per-token map."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    lm = net.model.text_model
    pos = torch.arange(x.shape[1], device=x.device)[None]
    layer = lm.layers[5]
    attn = layer.self_attn
    h = layer.input_layernorm(x)
    def heads(y):
        return y.reshape(1, x.shape[1], -1, attn.head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(heads(attn.q_proj(h)), heads(attn.k_proj(h)), *lm.rotary_emb(x, pos))
    k = repeat_kv(k[:, :, cols], attn.num_key_value_groups)
    a = ((q[:, :, span] @ k.transpose(-1, -2)) * attn.scaling).float().softmax(-1)
    if not 0 < word_count <= a.shape[2]:
        raise ValueError("Missing question span")
    old = a.mean((0, 1, 2))
    words = a[0, :, :word_count].mean(0)
    return old.cpu().numpy(), words.cpu().numpy()


def probe(engine, ids, span, visual, stem):
    # A text token can include punctuation. No candidate letter enters the new map.
    text = engine.tok.decode(ids[span], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    parsed = engine.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if not text.lstrip().startswith(stem.strip()) or parsed.input_ids != ids[span].tolist():
        raise ValueError("Cannot align question and prompt")
    stop = text.index(stem.strip()) + len(stem.strip())
    nwords = sum(a < stop for a, b in parsed.offset_mapping)
    if 640 <= len(ids) <= 768:
        x, cols = engine.hidden(ids, visual, 5, 768)
    else:
        from .replay_kernels import language
        cols = ids == engine.image_id
        h = engine.net.model.text_model.embed_tokens(ids[None])
        h[0, cols] = visual
        x = language(engine.net, h, 5)
    old, words = attend(engine.net, x, cols, span, nwords)
    return x, cols, old, relevance(words)


def indices(cols, kept):
    if len(kept) != K or len(set(kept)) != K or min(kept) < 0 or max(kept) >= 512:
        raise ValueError("Not 176 unique locations")
    mask = ~cols
    slots = torch.where(cols)[0]
    if len(slots) != 512:
        raise ValueError("Expected eight frames")
    mask[slots[kept]] = True
    return torch.where(mask)[0]


def suffix(net, x, pos):
    lm = net.model.text_model
    rope = lm.rotary_emb(x, pos)
    for layer in lm.layers[5:]:
        x = layer(x, attention_mask=None, position_ids=pos, position_embeddings=rope)
    return lm.norm(x)


def resume(engine, x, cols, kept, letters, *, compact=False, eager=False):
    from .replay_kernels import Graph
    from .replay_runner import pad_right
    if kept is None:
        pos = torch.arange(x.shape[1], device=x.device)
    else:
        pos = indices(cols, kept)
        x = x.index_select(1, pos)
        if compact:
            pos = torch.arange(len(pos), device=x.device)
    n = len(pos)
    size = next((k for k in (320, 352, 384, 416, 448) if n <= k), None)
    if eager or size is None:
        h = suffix(engine.net, x, pos[None])
    else:
        args = (pad_right(x, size), F.pad(pos[None], (0, size - n)))
        key = ("retain5", size)
        if key not in engine.graphs:
            engine.graphs[key] = Graph(lambda u, p: suffix(engine.net, u, p), *args)
        h = engine.graphs[key](*args)
    codes = [engine.tok.encode(" " + c, add_special_tokens=False) for c in letters]
    if not all(len(c) == 1 for c in codes):
        raise ValueError("Single-token choices required")
    return engine.net.lm_head(h[:, n-1:n])[0, 0, [c[0] for c in codes]].float().tolist()
