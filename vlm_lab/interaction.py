"""Find the object of an interaction independently of the person detector."""
import re
from .grounding import Target
from .instances import distinct,area
from .visual_help import absolute_box

PROP=re.compile(r"^(holding(?: up)?|carrying|riding|pushing|using|kicking) an? (.+)$")


def request(desc):
    m=PROP.fullmatch(desc.activity)
    if not m:
        return None
    phrase=m[2]
    return Target(phrase,phrase)


def attachment(person,obj,riding):
    x,y,u,v=person
    left,top,right,bottom=obj
    if min(u-x,v-y,right-left,bottom-top)<=0:
        return 0.
    # Both the horizontal offset and the height of contact matter for a rider.
    if riding:
        dx=abs(x+u-left-right)/(right-left+u-x)
        dy=abs(y+.80*(v-y)-top)/(bottom-top+v-y)
        return max(0.,1-dx-1.3*dy)
    px,py=(left+right)/2,(top+bottom)/2
    dx=max(x-px,0.,px-u)/(u-x)
    dy=max(y-py,0.,py-v)/(v-y)
    if area(obj)>3*area(person):
        return 0.
    return max(0.,1-1.6*dx-2*dy-.35*abs((py-y)/(v-y)-.52))


def link(person,items,desc):
    if not request(desc):
        return None
    pairs=[(s*attachment(person,obj,desc.activity.startswith("riding ")),obj) for s,obj in distinct(items,.22)]
    best=max(pairs,default=None)
    return best[1] if best and best[0]>=.14 else None


def explain(boxes,items,desc,roi=None):
    for box in boxes:
        person=box["box"]
        if roi:
            person=[(v-roi[j%2])/(roi[j%2+2]-roi[j%2]) for j,v in enumerate(person)]
        related=link(person,items,desc)
        if related:
            box["related"]=absolute_box(related,roi)
    return boxes
