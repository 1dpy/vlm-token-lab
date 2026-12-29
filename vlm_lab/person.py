"""Person candidates with action-conditioned grounding, keypoints and object contacts."""
import math
from functools import lru_cache
import numpy as np
from .grounding import iou
from .instances import area,distinct
from .interaction import request,attachment
from .zoom import candidates,measure


def action_boxes(detector,frame,desc):
    """Only read the subject token, never the ball, horse or hand in the phrase."""
    import torch
    text=desc.phrase+"."
    width=len(detector.proc.tokenizer(desc.noun.phrase,add_special_tokens=False).input_ids)
    with torch.inference_mode():
        batch=detector.proc(images=frame,text=text,return_tensors="pt").to(detector.device)
        out=detector.net(**batch)
        score=out.logits[0,:,1:1+width].sigmoid().mean(1)
        xy,wh=out.pred_boxes[0].chunk(2,dim=1)
        boxes=torch.cat((xy-wh*.5,xy+wh*.5),dim=1)
        return distinct(list(zip(score.tolist(),boxes.tolist())),.12)[:12]


def observe_one(frame,desc,people,pools,tiny,match,cache):
    from .zoom import locate
    full=candidates(pools)
    action=action_boxes(tiny,frame,desc)
    prop=request(desc)
    objects=distinct(tiny.detect(frame,prop),.12)[:12] if prop else []
    candidates_all=list(full)
    for score,box in action+[(p["confidence"]*.50,p["box"]) for p in people]:
        if score>=.17 and area(box)>.0004 and not any(iou(b,box)>.70 for _,b in candidates_all):
            candidates_all.append((score,box))
    rows=measure(frame,candidates_all[:20],desc,match,cache)
    local=locate(frame,pools,desc,match,cache)
    return dict(observations=rows,objects=objects,action=action,detected=full,
                local=local[0]["box"] if local else None)


def closest(box,people):
    person=max(people,key=lambda p:iou(p["box"],box),default=None)
    return person if person and iou(box,person["box"])>=.42 else None


def posture(pose,action):
    """Angles are measured in the view itself. Hidden joints cast no vote."""
    if not pose or action not in {"standing","sitting","walking","running","kneeling"}:
        return 0.
    points=pose["points"]
    legs=[]
    for side in (0,1):
        hip,knee,foot=[points[j+side] for j in (11,13,15)]
        if min(hip[2],knee[2],foot[2])<2:
            continue
        a,b=knee[0]-hip[0],knee[1]-hip[1]
        c,d=foot[0]-knee[0],foot[1]-knee[1]
        scale=math.hypot(a,b)*math.hypot(c,d)
        if scale<=1.e-6:
            continue
        straight=(a*c+b*d)/scale
        if action=="standing":
            value=straight-.68 if d>0 and b>0 else -.65
        elif action in ("sitting","kneeling"):
            value=.72-straight
        else:
            width=max(.001,pose["box"][2]-pose["box"][0])
            value=abs(points[15][0]-points[16][0])/width-.32 if min(points[15][2],points[16][2])>=2 else 0.
        legs.append(max(-1.,min(1.,value)))
    return sum(legs)/len(legs) if legs else 0.


def contact(box,pose,items,action):
    """Score wrist-to-rectangle distance, or pelvis-to-seat alignment for riding."""
    riding=action.startswith("riding ")
    best=0.
    for confidence,obj in items:
        if confidence<.16:
            continue
        left,top,right,bottom=obj
        if not riding and area(obj)>3*area(box):
            continue
        coarse=attachment(box,obj,riding)
        precise=None
        if pose:
            width,height=box[2]-box[0],box[3]-box[1]
            distances=[]
            for j in ((11,12) if riding else (9,10)):
                x,y,s=pose["points"][j]
                if s<1.5:
                    continue
                dx=max(left-x,x-right,0.)/width
                dy=(abs(y-top) if riding else max(top-y,y-bottom,0.))/height
                distances.append(math.hypot(dx,dy))
            if distances:
                precise=math.exp(-min(distances)*5.)
        score=.55*coarse if precise is None else .25*coarse+.75*precise
        best=max(best,score*min(1.,confidence/.5))
    return best


def choices(old,people,detail,activity):
    """Independent of ground truth. Scores and positions use the current ROI."""
    entries=detail["observations"]
    old=old or detail["local"]
    boxes=[old] if old else []
    for r in entries:
        b=r["box"]
        if not any(iou(b,c)>.60 for c in boxes):
            boxes.append(b)
    if not boxes:
        return [],np.zeros((0,5))
    def signals(b):
        person=closest(b,people)
        match=max(entries,key=lambda r:iou(b,r["box"]),default=None)
        if match and iou(b,match["box"])>=.35:
            appearance=.65*match["detail"]+.35*match["context"]-.5*match["generic"]
        else:
            appearance=None
        limb=posture(person,activity)
        return [float(b==old),person["confidence"] if person else 0.,limb,appearance,
                float(bool(detail["local"]) and iou(b,detail["local"])>=.5)]
    values=[signals(b) for b in boxes]
    appearance=[r[3] for r in values if r[3] is not None]
    for r in values:
        if r[3] is None:
            r[3]=float(np.mean(appearance)) if appearance else 0.
    x=np.array(values)
    x-=x.mean(axis=0)
    x*=np.array([1.,.6,1.,22.,.55])
    x=np.clip(x,-2.,2.)
    x[:,2:4]*=2.
    return boxes,x


def fit(examples):
    """L2-regularized conditional logistic choice, shared across person instances."""
    if any(t["split"] not in ("dev","hold","confirm") for t in examples):
        raise ValueError("Only the previous image groups can calibrate the ranker")
    pairs=[]
    for r in examples:
        x,y=r["x"],r["y"]
        if len(y)>1 and max(y)>=.5:
            target=(y>=.5).astype(float)
            pairs.append((x,target/target.sum()))
    w=np.zeros(5)
    for _ in range(20):
        grad=2.*w
        hessian=2.*np.eye(len(w))
        for x,y in pairs:
            logits=x@w
            p=np.exp(logits-logits.max())
            p/=p.sum()
            grad+=x.T@(p-y)
            mu=x.T@p
            hessian+=(x*p[:,None]).T@x-np.outer(mu,mu)
        step=np.linalg.solve(hessian,grad)
        w-=step
        if max(abs(step))<1.e-9:
            break
    return w


@lru_cache(maxsize=1)
def weights():
    from .person_results import encode,previous,PUBLIC
    rows=previous(PUBLIC/"dev.jsonl")
    if len(rows)!=54:
        raise ValueError("Missing action calibration records")
    return fit(encode(rows))


def select_index(x,coef):
    return int(np.argmax(x@coef)) if len(x) else 0


def protect_whole(boxes,activity,items):
    """When a held object is visible, avoid replacing its owner with a nested hand crop."""
    if len(boxes)<2 or not activity.startswith(("holding ","carrying ","using ")):
        return []
    parent=boxes[0]
    inside=[]
    for j,b in enumerate(boxes[1:],1):
        if area(b)>=.40*area(parent):
            continue
        w=max(0.,min(parent[2],b[2])-max(parent[0],b[0]))
        h=max(0.,min(parent[3],b[3])-max(parent[1],b[1]))
        if w*h>=.8*area(b) and any(s>=.25 and min(attachment(c,obj,False) for c in (b,parent))>=.4
                                   for s,obj in items):
            inside.append(j)
    return inside


def shortlist(boxes,x,coef,nested=(),activity=None):
    if not boxes:
        return []
    scores=x@coef
    for j in nested:
        scores[j]-=1.
    best=int(np.argmax(scores))
    # The body skeleton cannot decide a facial expression. For leg-based actions,
    # require more evidence than the appearance of the crop alone.
    if activity in ("smiling","talking"):
        best=0
    if activity in ("standing","sitting","walking","running","kneeling"):
        if x[best,2]<=x[0,2] and x[best,1]<=x[0,1]+.1:
            best=0
    ordered=[best]
    for j in np.argsort(-scores,kind="stable"):
        if scores[best]-scores[j]>2. or len(ordered)==3:
            break
        if all(iou(boxes[k],boxes[j])<.40 for k in ordered):
            ordered.append(int(j))
    return ordered


def render(primary,local,desc,people,detail,roi=None,*,enhanced=False):
    from .visual_help import absolute_box
    from .interaction import explain
    old=primary[0]["box"] if primary else None
    if old and roi:
        old=[(v-roi[j%2])/(roi[j%2+2]-roi[j%2]) for j,v in enumerate(old)]
    boxes,x=choices(old,people,detail,desc.activity)
    result=[]
    nested=protect_whole(boxes,desc.activity,detail["objects"]) if old or detail["local"] else []
    guard=desc.activity if old or detail["local"] else None
    ordered=shortlist(boxes,x,weights(),nested,guard)
    reason=""
    if guard in ("smiling","talking"):
        reason="关节点不能确认表情或说话，优先保留原判断。"
    elif ordered and ordered[0]==0 and select_index(x,weights())!=0:
        reason=("局部框只覆盖持物者的一部分，保留整人框。" if nested else
                "局部外观与原判断不同，但缺少更明确的姿态证据。")
    budget=len(ordered)
    if enhanced and ordered:
        from .action_rank import rank as rerank
        ordered,adjusted=rerank(old,people,detail,desc.activity,ordered[0],nested)
        if adjusted[0]!=boxes[ordered[0]]:
            reason+="结合重叠的人体框校准了首选范围。"
        if len(ordered)>1:
            reason+="备选按姿态、局部外观和物品接触重新排序。"
    for rank,j in enumerate(ordered):
        b=adjusted[rank] if enhanced else boxes[j]
        pose=closest(b,people)
        lines=[]
        if pose:
            for start,end in ((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
                              (11,13),(13,15),(12,14),(14,16)):
                a,c=pose["points"][start],pose["points"][end]
                if min(a[2],c[2])>=2:
                    lines.append(absolute_box(a[:2]+c[:2],roi))
        score=contact(b,pose,detail["objects"],desc.activity)
        row=dict(text=desc.label,noun=desc.noun.name,box=absolute_box(b,roi),source="model",
                 detector="action-rank",route="动作首选" if rank==0 else "补充候选" if rank>=budget else "动作备选",
                 action=dict(count=len(boxes),lines=lines,contact=round(score,3),reason=reason,
                             from_full=bool(old and j==0),pose=bool(pose),supplemental=rank>=budget))
        if local:
            row["windows"]=local[0].get("windows",[])
            row["evidence"]=local[0].get("evidence")
        result.append(row)
    return explain(result,detail["objects"],desc,roi)
