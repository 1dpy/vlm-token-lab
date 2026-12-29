"""Display-order invariant verification with one shared set of four visual maps."""
import numpy as np
from .semantic import compare


def permutations(options):
    """The same cycle is used under any input reordering, including ties in logits."""
    if not 2<=len(options)<=4 or len(set(options))!=len(options) or not all(s.strip() for s in options):
        raise ValueError("Expected two to four different options")
    order = sorted(range(len(options)),key=lambda i:(options[i].casefold(),options[i]))
    return [order[j:]+order[:j] for j in range(len(order))]


def use_text(options):
    words = {s.strip().casefold().rstrip(" .。!?？！") for s in options}
    return not ({"yes","no"}<=words or {"是","否"}<=words or {"是","不是"}<=words
                or all(s.isnumeric() for s in words))


def aligned(cycle,raw):
    n = len(cycle)
    x = np.asarray(raw,float)
    if (not 2<=n<=4 or x.shape!=(n,n) or not np.isfinite(x).all()
            or sorted(cycle[0])!=list(range(n))
            or any(p!=cycle[0][j:]+cycle[0][:j] for j,p in enumerate(cycle))):
        raise ValueError("Invalid rotation")
    return np.take_along_axis(x,np.argsort(cycle,axis=1),axis=1).mean(axis=0)


def combine(cycle,raw,evidence,times,anchors,enabled):
    b = aligned(cycle,raw)
    scores,details = compare(evidence,times,anchors,b)
    key = "fused" if evidence["pair"] else "best"
    # Do not use static similarities to ground bare yes/no answers or counts.
    final = scores[key] if enabled else b.tolist()
    prediction = max(cycle[0],key=final.__getitem__)
    return dict(balanced=b.tolist(),average=scores["mean8"],peak=scores["best"],
                weighted=scores["fused"],final=final),prediction,details


def read_cycle(runner,values,times,stem,options,base):
    from .evidence import apply_plan
    from .four_live import select,padded_choices
    from .order_probe import END
    letters = "ABCD"[:len(options)]
    cycle = permutations(options)
    scores = []
    for p in cycle:
        if p==list(range(len(p))):
            scores.append(base)
            continue
        text = stem+"\n"+"\n".join(f"{c}. {options[i]}" for c,i in zip(letters,p))
        ids,span = runner.prompt(text+END,times)
        chosen,padded = select(runner,ids,span,values)
        short = runner.inputs(ids,apply_plan(values,chosen),chosen.kept)
        if padded and short["input_ids"].shape[1]<=336:
            scores.append(padded_choices(runner,short,letters)[1])
        else:
            scores.append(runner.predict(short,letters)[1])
    return cycle,scores
