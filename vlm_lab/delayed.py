"""Select at block 4, preserve the visual stream through block 16, then compact."""
import time
import torch

from .llava import PATCHES, DynamicCache, capture, rotate_half, shrink
from .policy import merge, neighbors, question_score, select

CUT = 16


@torch.inference_mode()
def delayed(r, image, question, cfg, *, fuse=True, limit=6, diagnostic=False):
    if cfg.depth != 4 or not 1 <= limit <= 32:
        raise ValueError("Expected layer-four scoring and a short answer")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ids, pixels, first, qrows = r.prepare(image, question)
    hidden, sal, _ = r.vision(pixels, True)
    visual = hidden[1:]
    projected = r.model.multi_modal_projector(visual[None])
    tokens = r.lm.embed_tokens(ids)
    end = first + PATCHES
    x = torch.cat((tokens[:, :first], projected, tokens[:, end:]), 1)
    cache = DynamicCache(config=r.lm.config)
    pos = torch.arange(x.size(1), device=ids.device)
    next_pos = len(pos)
    attn = r.lm.layers[cfg.depth-1].self_attn
    with capture(attn.q_proj) as saved:
        x = r.step(x, cache, pos, end=cfg.depth)
    q = saved[attn.q_proj][:, qrows].reshape(1, -1, 32, attn.head_dim).transpose(1, 2)
    cos, sin = r.lm.rotary_emb(x, pos[qrows][None])
    q = q*cos[:, None] + rotate_half(q)*sin[:, None]
    keys = cache.layers[cfg.depth-1].keys[:, :, first:end]
    kept = select(question_score(q, keys, sal, cfg), cfg)
    del q, keys, saved
    x = r.step(x, cache, pos, start=cfg.depth, end=CUT)
    pos = torch.cat([pos[:first], first+kept, pos[end:]])
    # Prefill has contiguous positions up to the cut. Preserve original RoPE
    # coordinates after compacting every populated layer, including 1 to 4.
    shrink(cache, pos, CUT)
    old = x[0, first:end]
    x = x.index_select(1, pos)
    fused = 0
    if fuse:
        x[0, first:first+len(kept)], fused = merge(old, visual, kept, cfg)
    del old
    x = r.step(x, cache, pos, start=CUT)
    token = r.net.lm_head(r.lm.norm(x[:, -1:])).argmax(-1)
    torch.cuda.synchronize()
    ttft = (time.perf_counter()-start)*1000
    generated = [token.item()]
    if not all(layer.keys.size(-2) == len(pos) for layer in cache.layers):
        raise RuntimeError("Non-aligned compact cache")
    for j in range(limit-1):
        if generated[-1] == r.proc.tokenizer.eos_token_id:
            break
        x = r.step(r.lm.embed_tokens(token), cache, pos.new_tensor([next_pos+j]))
        token = r.net.lm_head(r.lm.norm(x)).argmax(-1)
        generated.append(token.item())
    elapsed = (time.perf_counter()-start)*1000
    out = dict(prediction=r.proc.tokenizer.decode(generated, skip_special_tokens=True).strip(),
               ids=generated, kept=kept.tolist(), count=len(kept), fused=int(fused),
               ttft=round(ttft, 3), elapsed=round(elapsed, 3),
               mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    if diagnostic and fuse:
        dest, weights = neighbors(visual, kept, cfg.similarity)
        out["links"] = [(a, b, w) for a, (b, w) in
                        enumerate(zip(kept[dest].tolist(), weights.tolist())) if w > 0]
    return out
