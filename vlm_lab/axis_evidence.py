"""R36. Protect both sides of the queried axis without assuming the answer."""
import re
import torch

from .adaptive_retention import anchors
from .llava import capture
from .qwen_replay import QwenReplay, SIZE, merge, pad, stages
from .r33_base import END, answer, check, prompt
from .r36_data import direction
from .selective_evidence import DEPTH, K, response

STOP = set('the a an this that there here is are does do any of on to at in or and it '
           'picture photo image part side looking look looks shown wearing'.split())


def roles(question, match):
    """Return horizontal/vertical axis and the content spans on either side."""
    name = match.group().lower()
    axis = 'x' if name.startswith(('left','right')) else 'y'
    binary = name in ('left of','right of','above','below')
    parts = [[],[]] if binary else [[]]
    for m in re.finditer(r"[a-z0-9]+(?:'[a-z]+)?",question,re.I):
        if m.start()<match.end() and m.end()>match.start():
            continue
        if m.group().lower() not in STOP:
            parts[int(binary and m.start()>=match.end())].append(m.span())
    # Degenerate fragments have no target noun. Use the remaining content only.
    return axis, [p for p in parts if p] or [[(0,len(question))]]


def token_groups(tok,question,span,parts):
    # The stem immediately follows Qwen's special vision-end token.
    ids = tok(question+END,return_offsets_mapping=True,add_special_tokens=False)
    offsets = [(i+span.start,a,b) for i,(a,b) in enumerate(ids.offset_mapping)
               if b>0 and a<len(question)]
    check(len(offsets)==span.stop-span.start, 'Prompt alignment')
    result = []
    for ranges in parts:
        active = [i for i,a,b in offsets if any(a<end and b>start for start,end in ranges)]
        check(active and max(active)<span.stop, 'Empty content selection')
        result.append(active)
    return result


def allocate(r, words, side, protect):
    """Resolve duplicate slots by union and refill from the original ranking."""
    check(r.shape==(256,) and words.shape in ((1,256),(2,256)), 'Unexpected role shape')
    fixed = anchors(r)
    score = words if len(words)==1 else words+(words-words.flip(0)).relu()
    score = score.index_fill(1,fixed,-torch.inf)
    if protect:
        allowed = torch.stack((~side,side))
        score = score[:,None,:].masked_fill(~allowed[None],-torch.inf)
    count = 8//(len(words)*(2 if protect else 1))
    slots = score.argsort(dim=-1,descending=True,stable=True)[...,:count].reshape(-1)
    priority = r.index_fill(0,fixed,torch.inf).index_fill(0,slots,torch.inf)
    kept = priority.argsort(descending=True,stable=True)[:K].sort().values
    return kept,slots


class AxisRunner(QwenReplay):
    def tail(self,first):
        def run(h,c,s,v,r,kept):
            ids = torch.arange(SIZE,device=h.device)
            take = torch.cat([ids[:first],kept+first,ids[first+256:]])
            z = h.index_select(1,take)
            y,counts = merge(h[0,first:first+256],v,kept,r)
            z[0,first:first+K] = y
            pe = tuple(x.index_select(2,take) for x in (c,s))
            return stages(self.m.lm,z,pe,DEPTH,36),counts
        return run

    @torch.inference_mode()
    def predict(self,im,question,method):
        if method in ('r34','full'):
            return self.run(im,question,method=='r34')
        check(method in ('axis','roles'), 'Unknown method')
        match = direction(question)
        if match is None:
            return self.run(im,question,True)
        axis,parts = roles(question,match)
        m = self.m
        visual = self.encode(im)
        x,pos,first,span = prompt(m,visual,question)
        n = x.shape[1]
        check(n<=SIZE and self.first in (None,first),'Unsupported graph shape')
        self.first = first
        lm = m.lm
        a = lm.layers[DEPTH-1].self_attn
        pe = lm.rotary_emb(x,pos)
        inputs = (pad(x,SIZE,1),*(pad(t,SIZE,2) for t in pe))

        def early(z,c,s):
            with capture(a.q_proj,a.k_proj) as raw:
                h = stages(lm,z,(c,s),0,DEPTH)
            return h,raw[a.q_proj],raw[a.k_proj]

        h,q,k = self.replay('early',lambda:early,*inputs)
        args = (a,q[:,:n],k[:,:n],pe,first)
        r = response(*args,span)
        groups = token_groups(m.proc.tokenizer,question,span,parts)
        words = torch.stack([response(*args,torch.tensor(indices,device=x.device)) for indices in groups])
        ids = torch.arange(256,device=x.device)
        side = (ids%16 if axis=='x' else ids//16)>=8
        # Only the tiny routing graph varies by number of roles and method.
        # The axis mask is an input, so it cannot stay fixed at capture time.
        key = method+str(len(groups))
        kept,slots = self.replay(key,lambda:lambda r,w,s:allocate(r,w,s,method=='axis'),r,words,side)
        z,counts = self.replay('guard',lambda:self.tail(first),h,*inputs[1:],visual[0],r,kept)
        last = n-256+K-1
        logits = m.net.lm_head(lm.norm(z[:,last:last+1]))[0,0]
        return dict(idx=kept.tolist(),counts=counts.tolist(),z=answer(m.proc.tokenizer,logits),
                    slots=slots.tolist(),axis=axis,roles=len(groups))
