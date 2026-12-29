"""Within-picture comparisons for ambiguous actions. No test labels at inference."""
import math
import numpy as np
from .person import closest,contact,choices,protect_whole
from .grounding import iou
from .instances import area
from .interaction import attachment

LEGS={"standing","sitting","kneeling","walking","running"}


def support(b,observations):
    return max((s*min(1.,iou(b,box)/.6)**2 for s,box in observations),default=0.)


def ownership(boxes,people,items,activity):
    """A prop near several hands is weaker evidence than one linked to just one person."""
    riding=activity.startswith("riding ")
    out=np.zeros((len(boxes),4))
    for conf,obj in items:
        if conf<.16:
            continue
        overlaps=[attachment(b,obj,riding) for b in boxes]
        near=[contact(b,p,[(conf,obj)],activity) for b,p in zip(boxes,people)]
        for i,b in enumerate(boxes):
            if not overlaps[i]:
                continue
            rival=max((value for j,value in enumerate(near) if j!=i and value and iou(b,boxes[j])<.30),default=0.)
            out[i]=np.maximum(out[i],[overlaps[i]*conf,near[i],max(0.,near[i]-rival),
                                      conf*overlaps[i]*(.5+.5*near[i])])
    return out


def features(old,people,detail,activity):
    boxes,earlier=choices(old,people,detail,activity)
    if not boxes:
        return [],np.empty((0,23))
    pose=[closest(b,people) for b in boxes]
    visual=detail["observations"]
    body=activity in LEGS
    prop=activity.startswith(("holding","carrying","riding"))
    source=old or detail["local"]
    nested=protect_whole(boxes,activity,detail["objects"]) if source else []
    motion=[]
    for j,b in enumerate(boxes):
        p=pose[j]
        conf=p["confidence"] if p else 0.
        joints=sum(k[2]>2 for k in p["points"][5:])/12 if p else 0.
        direct=support(b,detail["action"])
        noun=support(b,detail["detected"])
        matched=max(visual,key=lambda m:iou(b,m["box"]),default=None)
        similar=matched and iou(b,matched["box"])>=.35
        crop=[matched[k] for k in ("detail","context","generic")] if similar else [np.nan]*3
        motion.append([direct,noun,direct-noun,conf,joints,float(j in nested),
                       min(1.,math.log(max(1e-6,area(b))/.02)*.33),
                       *crop])
    z=np.array(motion)
    for k in [7,8,9]:
        a=z[:,k]
        valid=np.isfinite(a)
        a[~valid]=a[valid].mean() if valid.any() else 0.
    z=np.column_stack([z,z[:,7]-z[:,9],z[:,8]-z[:,9]])
    z-=z.mean(axis=0)
    z*=np.array([2,2,2,1,1,1,1,20,20,20,30,30])
    own=ownership(boxes,pose,detail["objects"],activity) if prop else np.zeros((len(boxes),4))
    own-=own.mean(axis=0)
    x=np.column_stack([earlier,z,own,earlier[:,0]*body,earlier[:,0]*prop])
    return boxes,np.clip(x,-3,3)


def train(items,penalty=4.):
    if any(t["split"] not in {"dev","hold","confirm","new","check"} for t in items):
        raise ValueError("Fresh labels are excluded from fitting")
    pairs=[]
    for row in items:
        x,y=row["features"],row["y"]
        if len(x)>1 and y.max()>=.50:
            pos=(y>=.50).astype(float)
            pairs.append((x,pos/pos.sum()))
    if not pairs:
        raise ValueError("No usable action calibration rows")
    w=np.zeros(pairs[0][0].shape[1])
    for _ in range(20):
        g=penalty*w
        h=penalty*np.eye(len(w))
        for x,y in pairs:
            v=x@w
            p=np.exp(v-v.max())
            p/=p.sum()
            g+=x.T@(p-y)
            mean=x.T@p
            h+=x.T@(p[:,None]*x)-np.outer(mean,mean)
        step=np.linalg.solve(h,g)
        w-=step
        if abs(step).max()<1.e-8:
            break
    return w


def refine(box,people,detail):
    """Each source casts at most one vote for the extent of the selected person."""
    votes=[]
    for bank in (detail["detected"],detail["action"],[(p["confidence"],p["box"]) for p in people]):
        matches=[(s*iou(box,b),b) for s,b in bank if s>.18 and iou(box,b)>.30]
        if matches:
            votes.append(max(matches)[1])
    return np.clip(.5*(np.array(box)+np.mean(votes,axis=0)),0,1).tolist() if votes else box


def rank(old,people,detail,activity,first,nested):
    """Keep the chosen identity. Use complementary cues to fill distinct runner-up slots."""
    boxes,x=features(old,people,detail,activity)
    if not boxes:
        return [],[]
    # pose confidence, limb state, crop match, action and noun detections, unique contact
    score=x[:,[1,2,3,5,6,19]].sum(axis=1)
    for j in nested:
        score[j]-=1.
    ids=[first]
    for k in np.argsort(-score,kind="stable"):
        if len(ids)==3:
            break
        if all(iou(boxes[j],boxes[k])<.4 for j in ids):
            ids.append(int(k))
    refined=[refine(boxes[j],people,detail) for j in ids]
    return ids,refined
