"""Instance separation and ranking. All comparisons happen inside the user's crop."""
import math

from .grounding import NAMES, SIDES, iou
from .visual_help import absolute_box


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def distinct(items, minimum=.15):
    output = []
    for score, raw in sorted(items,key=lambda x:-x[0]):
        if score<minimum or not math.isfinite(score) or not all(map(math.isfinite,raw)):
            continue
        box = [max(0.,min(1.,v)) for v in raw]
        if min(box[2]-box[0],box[3]-box[1]) < .005:
            continue
        if any(iou(box,b)>.45 for _,b in output):
            continue
        output.append((score,box))
    return output


def agreement(tiny, base):
    primary = distinct(tiny)
    secondary = distinct(base)
    output = []
    for score, box in primary:
        match = max(secondary,key=lambda item:iou(box,item[1]),default=None)
        if match is not None and iou(box,match[1]) >= .50:
            confidence, ref = match
            support = confidence*iou(box,ref)
            fraction = .25*support/(score+support)
            box = [a+(b-a)*fraction for a,b in zip(box,ref)]
            score = score+.15*(1-score)*support
        output.append((score,box))
    for score, box in secondary:
        if score>=.30 and not any(iou(box,b)>.30 for _,b in primary):
            output.append((.60*score,box))
    return sorted(output,key=lambda p:-p[0])


def individual(items):
    """Reject a union box if it encloses two supported, distinct instances."""
    if not items:
        return []
    # Weak nested proposals can reveal a group box, but they should not
    # automatically receive a number in an ordered list.
    floor=max(.15, .30*items[0][0])
    kept=[]
    for score, box in items:
        if score<floor:
            continue
        x,y,u,v=box
        children=[b for c,b in items if c>=max(floor,.40*score) and area(b)<.65*area(box)
                  and x<(b[0]+b[2])/2<u and y<(b[1]+b[3])/2<v]
        if any(iou(a,b)<.12 for i,a in enumerate(children) for b in children[i+1:]):
            continue
        kept.append((score,box))
    return kept


def by_order(items, side):
    """Give each proposal at most one slot, preserving spatial order.

    Use detector scores as soft inclusion weights, not calibrated probabilities.
    The prefix recurrence estimates how many earlier boxes are genuine. The
    second recurrence selects a monotone subsequence maximizing slot support.
    """
    axis, sign = SIDES[side]
    ordered = sorted(items,key=lambda p:-sign*(p[1][axis]+p[1][axis+2]))
    prefix = [1.] + [0.]*10
    paths = [(0.,[])] + [(-math.inf,[]) for _ in range(10)]
    for item in ordered:
        weight = min(.999,item[0])
        for j in range(9,-1,-1):
            total, path = paths[j]
            utility = total + prefix[j]*weight
            if utility > paths[j+1][0]:
                paths[j+1] = utility,path+[item]
            prefix[j] = prefix[j]*(1-weight) + (prefix[j-1]*weight if j else 0.)
    return max(paths,key=lambda p:p[0])[1]


def by_zone(items, zone):
    """Penalize crossing a cell boundary more than an offset inside the cell."""
    def priority(pair):
        s,b = pair
        errors = [abs(1.5*(b[j]+b[j+2])-zone[j]-.5) for j in (0,1)]
        return s - 2*sum(max(0.,v-.5) for v in errors) - .30*sum(errors)
    return max(items,key=priority)


def resolve(tiny, base, request, roi=None, *, hard_order=False):
    ranked = agreement(tiny,base)
    if not ranked or ranked[0][0]<.20:
        return []
    choices = individual(ranked) or ranked[:1]
    if request.zone:
        choices = [by_zone(choices,request.zone)]
    elif request.ordinal and not hard_order:
        order = by_order(choices,request.side)
        choices = order[request.ordinal-1:request.ordinal]
    elif request.side:
        # A single false positive shifts every subsequent ordinal.
        choices = [p for p in choices if p[0]>=max(.20,.60*choices[0][0])]
        axis, sign = SIDES[request.side]
        def coordinate(item):
            b = item[1]
            return (b[axis]+b[axis+2])/2
        choices.sort(key=lambda pair:-sign*coordinate(pair))
        index = max(0,request.ordinal-1)
        if index>=len(choices):
            return []
        if not request.ordinal and sign*(coordinate(choices[index])-.5)<-.10:
            return []
        choices = [choices[index]]
    else:
        choices = [p for p in choices if p[0]>=max(.20,.50*choices[0][0])][:8]
    noun = next((n for n,v in NAMES.items() if v==request.phrase),request.phrase)
    return [dict(text=request.name, box=absolute_box(box,roi), source="model", noun=noun,
                 detector="grounding-dino-pair" if base else "grounding-dino-tiny",
                 score=round(s,5)) for s,box in choices]
