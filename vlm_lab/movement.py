"""Resolve motion in the requested coordinate system, or defer to the VLM."""
import re

import numpy as np
from .tracking import track,DIR
from .flow import tracks

LABELS=DIR+("顺时针","逆时针","靠近","远离","上下往返")
INVERSE=(0,3,4,1,2,7,8,5,6,10,9,12,11,13)


def consistent(v,threshold,n,portion=.45):
    v=np.asarray(v)
    good=v[abs(v)>threshold]
    if len(good)<max(2,portion*n) or abs(np.sign(good).mean())<.67:
        return 0
    return int(np.sign(np.median(good)))


def reference(question):
    if re.search("比较|相比|关系|相向|相反|参照|自己|自身|为什么|原因|之间的位置|拐|哪儿去|哪里|哪一个|部位|怎么做|开始|先|再|最后|几次|经过|时刻|同时|分别|然后|前后|转弯|轨迹|速度|哪种|和|以及|左右两|从哪.*到哪儿",question):
        return None
    if re.search("时针|旋转|转动",question):
        return None if "绕" in question else "turn"
    if re.search("相对(于)?(镜头|相机)|距离怎么",question):
        return "zoom"
    if "相对" in question and not re.search("(镜头|相机)相对",question):
        return None
    if not re.search("方向|哪一侧|[往朝向]哪|平移|哪.*到哪|怎么移动",question):
        return None
    if re.search("(?:^|[，。中里是的])(?:镜头|相机|摄影机)(?!看)",question):
        return "camera"
    return "subject"


def estimate(obs,question,n):
    """n is the number of adjacent pairs, including failed matches."""
    ref=reference(question)
    if not ref or len(obs)<max(2,.5*n):
        return None
    dx,dy,mx,my,s,rot,z,_=obs.T
    zoom=consistent(z,.004,n)
    if ref=="turn":
        turn=consistent(rot,.009,n)
        if turn:
            return (9 if turn>0 else 10),"turn"
        return None
    if ref in ("camera","zoom"):
        if zoom and "平移" not in question:
            return (11 if zoom>0 else 12),"zoom"
        if ref=="zoom":
            return None
        x,y=-dx,-dy
        key="camera"
    else:
        # Local motion is interpretable only over a nearly still background.
        stable=(np.hypot(dx,dy)<1.5)&(s>.58)
        x,y=mx[stable],my[stable]
        key="subject"
    if len(x)<2:
        return None
    h,v=consistent(x,1.,n,.38),consistent(y,1.,n,.38)
    if h and np.median(abs(x))>1.6*np.median(abs(y)):
        return (5 if h>0 else 7),key
    if v and np.median(abs(y))>1.6*np.median(abs(x)):
        return (6 if v>0 else 8),key
    return None


def anchors(path):
    """Retain both endpoints and the point nearest half accumulated distance."""
    a=np.asarray(path)
    dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a[:,1:3],axis=0),axis=1))]
    mid=(1+int(abs(dist[1:-1]-dist[-1]/2).argmin()) if dist[-1]>.01 else len(a)//2)
    return [path[j] for j in (0,mid,-1)]


def response(value,key,result=None):
    name=LABELS[value]
    if key=="target":
        phrase="基本静止" if value==0 else ((name if name.startswith("向") else "向"+name+"方")+"移动")
        points=anchors(result["track"])
        dx,dy=result["dx"],result["dy"]
        note=f"跟踪到 {len(result['track'])} 帧。水平位移 {dx:+.1%} 画宽，垂直位移 {dy:+.1%} 画高。右、下为正。"
        return dict(value=value,key=key,text="画面中，目标"+phrase+"。",note=note,points=points)
    if key=="turn":
        text=f"画面中心附近的纹理呈{name}旋转。"
        note="比较连续帧中纹理绕画面中心的转动方向。"
    elif key=="zoom":
        text="画面在拉近，主体与镜头看起来越来越近。" if value==11 else "画面在拉远，主体与镜头看起来越来越远。"
        note="根据画面纹理的扩张或收缩判断，单凭画面不能区分变焦和实际前后移动。"
    elif key=="camera":
        text=f"镜头在{name}移动。"
        note=f"背景整体{LABELS[INVERSE[value]]}移动，按背景静止估算镜头方向。"
    else:
        text=f"画面中的主要运动{name}。"
        note="背景近似静止，按运动特征点的主方向判断。多目标时请核对采样帧。"
    return dict(value=value,key=key,text=text,note=note,points=[])


def camera_stable(obs):
    """A moving foreground or a pan reversal can disagree with the global median."""
    return len(obs)>0 and np.mean(np.asarray(obs)[:,4]>.7)>=.75


def resolve(frames,question,observer=None,*,initial=False):
    from .tracking import PATTERN
    if PATTERN.search(question):
        hit=track(frames,question)
        if hit and hit["use"]:
            return response(hit["value"],"target",hit)
    elif reference(question):
        obs=tracks(frames)
        vote=estimate(obs,question,len(frames)-1)
        if not initial:
            if vote and vote[1]=="camera" and not camera_stable(obs):
                return None
            if observer is not None:
                from .subject_track import subject,movement
                name=subject(question)
                if name:
                    points=observer(name)
                    found=movement(points,question)
                    if found:
                        return found
        if vote:
            return response(*vote)
    return None
