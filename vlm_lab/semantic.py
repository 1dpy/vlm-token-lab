"""Question-guided pooling of frame-level evidence. No task or label input."""
import re
import numpy as np

PAIR = re.compile(r"^(?:from\s+(.+?)\s+to\s+(.+)|从(.+?)(?:切换到|变成|转到|到)(.+))$", re.I)


def split_option(option):
    m = PAIR.fullmatch(option.strip().rstrip("。.!！").strip())
    if m is None:
        return None
    a,b = m.groups()[:2] if m[1] else m.groups()[2:]
    return a.strip(),b.strip()


def direction(stem):
    later = re.search(r"\b(after|next|last|finally|end)\b|后来|最后|接下来|之后",stem,re.I)
    earlier = re.search(r"\b(before|first|initially|beginning|start)\b|起初|首先|开始|之前",stem,re.I)
    return int(bool(later))-int(bool(earlier))


def observe(model, embeddings, stem, options):
    """Option names never carry their position. Only numeric evidence leaves this step."""
    x = np.asarray(embeddings,float)
    if x.ndim!=2 or len(x)!=8 or not 2<=len(options)<=4:
        raise ValueError("Expect eight previews and two to four choices")
    pairs = [split_option(s) for s in options]
    directed = all(pairs)
    words = [w for p in pairs for w in p] if directed else options
    texts = [stem.strip().lower()]+[w.strip().lower() for w in words]
    raw = x @ model.texts(texts).astype(float).T
    return dict(query=raw[:,0].tolist(), matches=raw[:,1:].tolist(),
                pair=directed, direction=direction(stem),
                gram=(x@x.T).tolist())


def weights(gram, times, toward):
    # Dense runs of almost identical observations share a vote. A directional
    # question puts more mass near the appropriate end, never masking a frame.
    density = np.exp((gram-1.)*10).sum(axis=1)
    z = times-times[0]
    u = z/z[-1] if z[-1]>0 else np.linspace(0,1,len(z))
    w = np.exp(toward*(2*u-1))/density
    return w/w.sum()


def boundary(gram):
    """Single change point, maximizing weighted separation of the two centroids."""
    n = len(gram)
    contrast = []
    for k in range(1,n):
        d = np.r_[np.full(k,1/k),np.full(n-k,-1/(n-k))]
        contrast.append(k*(n-k)*(d@gram@d))
    return max(range(1,n),key=lambda k:(round(contrast[k-1],7),-abs(2*k-n)))


def pool(scores,gram,times,toward,pair,density=True):
    similarity = gram if density else np.eye(len(times))
    if not pair:
        w = weights(similarity,times,toward)
        # Weighted log-mean-exp, in cosine units. Brief evidence survives
        # without allowing one noisy frame to represent the entire video.
        top = scores.max(axis=0)
        pooled = top+np.log(w@np.exp(100*(scores-top)))/100
        return pooled, [w.tolist()], None
    cut = boundary(gram)
    early = weights(similarity[:cut,:cut], times[:cut],0)
    late = weights(similarity[cut:,cut:], times[cut:],0)
    left = np.pad(early,(0,len(times)-cut))
    right = np.pad(late,(cut,0))
    # Keep absolute support and subtract the evidence for the reversed change.
    a,b = scores[:,::2],scores[:,1::2]
    forward = (left@a+right@b)/2
    backward = (right@a+left@b)/2
    return forward+.5*(forward-backward), [left.tolist(),right.tolist()], cut


def compare(evidence,times,anchors,base):
    query,raw,g = (np.asarray(evidence[k],float) for k in ("query","matches","gram"))
    pair,trend = evidence["pair"],evidence["direction"]
    t,a,b = np.asarray(times,float), np.asarray(anchors), np.asarray(base,float)
    if (not isinstance(pair,bool) or trend not in (-1,0,1) or g.shape!=(8,8)
            or t.shape!=(8,) or np.any(np.diff(t)<0) or query.shape!=(8,)
            or a.shape!=(4,) or not np.issubdtype(a.dtype,np.integer)
            or a[0]!=0 or a[-1]!=7 or (np.diff(a)<=0).any()
            or b.ndim!=1 or not 2<=len(b)<=4 or raw.shape!=(8,len(b)*(1+pair))
            or not all(np.isfinite(x).all() for x in (raw,g,t,b,query))
            or not np.allclose(g,g.T) or not np.allclose(np.diag(g),1.,atol=1e-5)
            or max(np.abs(x).max() for x in (g,raw,query))>1.00001):
        raise ValueError("Invalid semantic evidence")
    unordered = (raw[:,::2]+raw[:,1::2])/2 if pair else raw
    selected = int(a[query[a].argmax()])
    pooled,w,cut = pool(raw,g,t,trend,pair)
    four = pool(raw[a],g[np.ix_(a,a)],t[a],trend,pair)[0]
    ends = pool(raw[::7],g[::7,::7],t[::7],trend,pair)[0]
    reverse = pool(raw[::-1],g[::-1,::-1],t,trend,pair)[0]
    uniform = pool(raw,g,t,0,pair,density=False)[0]
    no_density = pool(raw,g,t,trend,pair,density=False)[0]
    # Same scale and decoder term for all pooling controls.
    def combine(v):
        return (100*(v-v.mean())+.5*(b-b.mean())).tolist()
    scores = dict(single=combine(unordered[selected]), best=combine(unordered.max(0)),
                  mean4=combine(unordered[a].mean(0)), mean8=combine(unordered.mean(0)),
                  ends=combine(ends), pooled4=combine(four), reverse=combine(reverse),
                  single8=combine(unordered[query.argmax()]),
                  flat=combine(uniform), no_density=combine(no_density),
                  vision=pooled.tolist(), fused=combine(pooled))
    return scores,dict(weights=w,cut=cut,selected=selected,trend=trend)
