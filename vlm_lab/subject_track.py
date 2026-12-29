"""Sparse Chinese noun-conditioned tracking on the local CPU detector."""
import re
import numpy as np
from .grounding import Target,NAMES
from .attributes import PEOPLE,PROPS
from .instances import distinct
from .movement import reference

WORDS={**NAMES,**PROPS,**PEOPLE,"人":"person","男":"man","女":"woman","运动员":"athlete","滑冰的人":"skater",
       "男子":"man","女运动员":"female athlete","篮球":"basketball","足球":"soccer ball","皮球":"ball","小球":"ball",
       "太阳":"sun","月亮":"moon","电梯":"elevator","风筝":"kite","斑马":"zebra","机械臂":"robotic arm",
       "扫地机器人":"robot vacuum cleaner","装甲车":"armored vehicle","机器人":"robot","行李箱":"suitcase",
       "水母":"jellyfish","海豚":"dolphin","战机":"jet fighter","小狗":"dog","小猫":"cat","摩托车":"motorcycle"}
# Find only one named subject. Avoid matching part of a compound description.
def subject(q):
    if reference(q) not in ("subject","zoom") or re.search("距离怎么|哪只|哪位|从左|穿着|戴着|几个|先后|两[个只位名辆]|相对(?!于?镜头|于?相机)|[红黄绿蓝黑白紫橙]色",q):
        return None
    s=re.sub(r"从(镜头|观众这边|屏幕上|画面上)看|画面里?的?|画面中|视频中|请用一句短话回答。?|相对于?(镜头|相机)|镜头|最近的|哪一侧|方向|哪个|这个|那个|这只|那只|哪里|往哪边|怎么移动|移动|向哪边|运动[？?]","",q)
    for word in sorted(WORDS,key=len,reverse=True):
        if word in s and word not in ("男","女","左","右","上","下","手","边","身","屏幕","画","头","这","影","一","相机","镜头","照片","背景","画面"):
            other=s.replace(word,"")
            if any(n in other for n in WORDS if len(n)>=2 and n not in ("画面","视频","镜头","屏幕","方向","相机")):
                return None
            return Target(word,WORDS[word])
    return None


class Observer:
    def __init__(self):
        from .grounding import Grounder
        self.model=Grounder("cpu")
        self.model.proc.image_processor.size={"shortest_edge":384,"longest_edge":608}

    def read(self,frames,t):
        seq=[]
        pick=np.linspace(0,len(frames)-1,min(7,len(frames))).round().astype(int)
        for k in pick:
            candidates=distinct(self.model.detect(frames[k],t),.17)[:6]
            seq.append([int(k),[[round(s,6),[round(x,6) for x in b]] for s,b in candidates]])
        return seq


def movement(sample,q):
    """Require a sustained monotone trend. Long pairs get more votes than adjacent jitter."""
    from .movement import response
    points=[]
    peak=np.median([items[0][0] for _,items in sample if items] or [0.])
    for k,items in sample:
        candidates=[]
        for s,(x,y,u,v) in items:
            if s<max(.25,.55*peak) or (u-x)*(v-y)>.72:
                continue
            candidates.append([k,(x+u)/2,(y+v)/2,u-x,v-y,s])
        if candidates:
            points.append(candidates[0])
    if len(points)<max(3,len(sample)*.5):
        return None
    a=np.asarray(points)
    if np.median(a[:,5])<.31 or a[-1,0]-a[0,0]<sample[-1][0]*.4:
        return None
    # Estimate full-span displacement from pairwise slopes, ignoring short intervals.
    t=(a[:,0]-a[0,0])/(a[-1,0]-a[0,0])
    i,j=np.where(t[None,:]-t[:,None]>=.32)
    if len(i)<2:
        return None
    z=np.column_stack((a[:,1:3],np.log(a[:,3]*a[:,4])))
    dif=(z[j]-z[i])/(t[j]-t[i])[:,None]
    shift=np.median(dif,axis=0)
    if reference(q)=="zoom":
        axis=2
        if abs(shift[2])<.42:
            return None
        value=11 if shift[2]>0 else 12
    else:
        axis=int(np.argmax(abs(shift[:2])))
        if abs(shift[axis])<.065:
            return None
        value=(6 if shift[1]>0 else 8) if axis else (5 if shift[0]>0 else 7)
        side=1-axis
        if abs(shift[side])>.55*abs(shift[axis]):
            if (dif[:,side]*shift[side]>0).mean()<.8:
                return None
            value=(1 if shift[1]<0 else 2) if shift[0]>0 else (4 if shift[1]<0 else 3)
    if (dif[:,axis]*shift[axis]>0).mean()<.8 or (z[-1,axis]-z[0,axis])/shift[axis]<.45:
        return None
    from .movement import anchors,LABELS
    result=response(value,"zoom" if axis==2 else "subject")
    result["key"]="object"
    result["points"]=anchors(points)
    result["note"]=f"在 {len(points)} 个时刻找到目标，比较间隔较远的画面，用多数一致的变化判断。"
    if axis==2:
        result["text"]="目标在画面中变"+("大，像是在靠近镜头。" if value==11 else "小，像是在远离镜头。")
    else:
        label=LABELS[value] if value>4 else "向"+LABELS[value]+"方"
        result["text"]="画面中，目标"+label+"移动。"
    return result


def collect():
    import torch,json
    from .direction_study import natural,load,previous,OUT
    torch.set_num_threads(3)
    path=OUT/"subjects.jsonl"
    seen={r["code"] for r in previous(path)}
    model=Observer()
    with path.open("a",encoding="utf8") as f:
        for r in natural():
            t=subject(r["q"])
            if t and r["code"] not in seen:
                sample=model.read(load(r)[0],t)
                print(json.dumps(dict(code=r["code"],sample=sample)),file=f,flush=True)
                print(r["code"],t.phrase,len(sample),flush=True)


if __name__=="__main__":
    collect()
