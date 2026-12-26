"""First-step distribution diagnostics over the entire LM vocabulary, in nats."""
import numpy as np


def distribution(logits):
    x=np.asarray(logits,dtype=np.float64)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Expected a vector of finite logits")
    p=np.exp(x-x.max())
    return p/p.sum()


def entropy(p):
    a=p[p>0]
    return -float(np.sum(a*np.log(a)))


def measure(reference,logits):
    p,q=distribution(reference),distribution(logits)
    if p.shape!=q.shape:
        raise ValueError("Different vocabularies")
    h,hq,hm=entropy(p),entropy(q),entropy(.5*(p+q))
    return dict(entropy=hq,mixture=hm,js=max(0.,hm-.5*(h+hq)),
                tv=float(np.abs(p-q).sum()/2),top_p=float(q.max()),
                full_choice_p=float(q[p.argmax()]),exact=bool(np.array_equal(reference,logits)))
