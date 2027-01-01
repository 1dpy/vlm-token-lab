"""R35. Keep the same 16 spatial anchors; allocate 16 slots by residual evidence."""
import torch
from torch.nn import functional as F

from .llava import capture
from .qwen_replay import QwenReplay, SIZE, merge, pad, stages
from .r33_base import answer, check, prompt
from .selective_evidence import DEPTH, K, response

VARIANTS = ('coverage', 'contrast')


def anchors(r):
    tiles = torch.arange(256, device=r.device).view(4,4,4,4).transpose(1,2).reshape(16,16)
    return tiles.gather(1, r[tiles].argmax(1, keepdim=True)).flatten()


def allocate(v, r, background=None):
    """Discount nearby evidence already represented by the mandatory anchors."""
    if r.shape != (256,) or v.ndim != 2 or v.shape[0] != 256:
        raise ValueError('Expected 16 by 16 grid')
    fixed = anchors(r)
    ids = torch.arange(256, device=r.device)
    xy = torch.stack([ids//16, ids%16], 1)
    near = (xy[:,None]-xy[fixed][None]).abs().amax(2) <= 3
    unit = F.normalize(v.float(), dim=1)
    sim = (unit @ unit[fixed].T).clamp(0, 1)
    covered = sim.masked_fill(~near, 0).amax(1).square()
    evidence = r if background is None else r + (r-background).relu()
    score = (evidence * (1-covered)).index_fill(0, fixed, -torch.inf)
    extra = score.argsort(descending=True, stable=True)[:K-16]
    return torch.cat([fixed, extra]).sort().values


class RetentionRunner(QwenReplay):
    """Matched to the frozen R34 graphs. Only the compact tail changes."""
    def tail(self, first, fusion):
        def run(h, c, s, v, r, *background):
            kept = allocate(v, r, *background)
            idx = torch.arange(SIZE, device=h.device)
            take = torch.cat([idx[:first], kept+first, idx[first+256:]])
            z = h.index_select(1, take)
            if fusion:
                y, counts = merge(h[0, first:first+256], v, kept, r)
                z[0, first:first+K] = y
            else:
                counts = kept.new_zeros(2)
            pe = tuple(t.index_select(2, take) for t in (c,s))
            return stages(self.m.lm, z, pe, DEPTH, 36), kept, counts
        return run

    @torch.inference_mode()
    def predict(self, im, question, method, fusion=True):
        if method in ('full', 'r34'):
            check(fusion, 'Deletion only for the new selection')
            return self.run(im, question, method == 'r34')
        check(method in VARIANTS, 'Unknown selection')
        m = self.m
        visual = self.encode(im)
        x, pos, first, span = prompt(m, visual, question)
        n = x.shape[1]
        check(n <= SIZE and self.first in (None, first) and span.stop < n, 'Unverified shape')
        self.first = first
        lm = m.lm
        attn = lm.layers[DEPTH-1].self_attn
        pe = lm.rotary_emb(x, pos)
        inputs = (pad(x, SIZE, 1), *(pad(t, SIZE, 2) for t in pe))

        def early(z, c, s):
            with capture(attn.q_proj, attn.k_proj) as raw:
                h = stages(lm, z, (c,s), 0, DEPTH)
            return h, raw[attn.q_proj], raw[attn.k_proj]

        h, q, k = self.replay('early', lambda:early, *inputs)
        args = (attn, q[:,:n], k[:,:n], pe, first)
        r = response(*args, span)
        background = (response(*args, slice(span.stop,n)),) if method == 'contrast' else ()
        name = method if fusion else method + '_drop'
        z, kept, counts = self.replay(name, lambda:self.tail(first, fusion),
                                      h, *inputs[1:], visual[0], r, *background)
        last = n - 256 + K - 1
        logits = m.net.lm_head(lm.norm(z[:,last:last+1]))[0,0]
        return dict(idx=kept.tolist(), counts=counts.tolist(), z=answer(m.proc.tokenizer, logits))
