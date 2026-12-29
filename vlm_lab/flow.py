"""Optional evidence for camera and movement questions. No labels, only pixels."""
import re
import numpy as np


def tracks(frames):
    """Track well-localized corners both ways. Reject unreliable matches and hard cuts."""
    import cv2
    gray=[]
    for im in frames:
        w,h=im.size
        scale=320/max(w,h)
        gray.append(cv2.resize(cv2.cvtColor(np.asarray(im.convert("RGB")),cv2.COLOR_RGB2GRAY),
                               (max(12,round(w*scale)),max(12,round(h*scale))),interpolation=cv2.INTER_AREA))
    obs=[]
    for a,b in zip(gray,gray[1:]):
        pts=cv2.goodFeaturesToTrack(a,240,.012,5,blockSize=5)
        if pts is None or len(pts)<10:
            continue
        out,status,error=cv2.calcOpticalFlowPyrLK(a,b,pts,None,winSize=(21,21),maxLevel=3)
        rev,status2,_=cv2.calcOpticalFlowPyrLK(b,a,out,None,winSize=(21,21),maxLevel=3)
        ok=(status[:,0]==1)&(status2[:,0]==1)&(np.linalg.norm(pts-rev,axis=2)[:,0]<1.2)&(error[:,0]<22)
        x,y=pts[ok,0],out[ok,0]
        if len(x)<10 or len(x)<len(pts)*.25:
            continue
        d=y-x
        moving=d[np.linalg.norm(d,axis=1)>1.1]
        # Median of moving features avoids diluting a small foreground object.
        md=np.median(moving,axis=0) if len(moving)>=5 else np.zeros(2)
        strength=np.linalg.norm(md)/(1.e-6+np.mean(np.linalg.norm(moving,axis=1))) if len(moving)>=5 else 0.
        center=np.array(a.shape[::-1])*.5
        src=x-center
        dist=np.linalg.norm(src,axis=1)
        valid=dist>12
        if valid.sum()<5:
            continue
        v=src[valid]
        delta=d[valid]-np.median(d,axis=0)
        r=(dist[valid]**2)
        omega=(v[:,0]*delta[:,1]-v[:,1]*delta[:,0])/r
        expand=(v*delta).sum(axis=1)/r
        obs.append([*np.median(d,axis=0),*md,min(float(strength),1.),
                    float(np.median(omega)),float(np.median(expand)),len(x)])
    return np.asarray(obs,dtype=float).reshape((-1,8))


def evidence(values,question):
    if len(values)<2:
        return ""
    dx,dy,mx,my,strength,rot,zoom,n=values.T
    def consistent(v,threshold):
        good=abs(v)>threshold
        return bool(good.sum()>=max(2,len(v)*.4) and abs(np.sign(v[good]).mean())>.66)
    if re.search("旋转|时针|转动",question):
        if not consistent(rot,.009):
            return ""
        return "可跟踪区域绕画面中心呈"+("顺时针" if np.median(rot)>0 else "逆时针")+"运动"
    camera=bool(re.search("镜头|相机|距离",question))
    if consistent(zoom,.003 if camera else .015) and abs(np.median(zoom))>(.004 if camera else .015):
        return ("画面纹理向外扩张，通常表示在接近或向前推进" if np.median(zoom)>0 else
                "画面纹理向内收缩，通常表示在远离或向后退")
    if camera:
        if consistent(dx,1.4) and abs(np.median(dx))>1.5*abs(np.median(dy)):
            return "背景大致向"+("右" if np.median(dx)>0 else "左")+"移动，相机平移方向通常相反"
        return ""
    mask=strength>.5
    if mask.sum()<len(values)*.6 or re.search("往哪里|从哪|从画面|相比|关系|相对",question):
        return ""
    x,y=np.median(mx[mask]),np.median(my[mask])
    if consistent(mx[mask],1.) and abs(x)>1.4*abs(y) and abs(x)>1:
        return "主要运动点由"+("左向右" if x>0 else "右向左")+"移动"
    if consistent(my[mask],1.) and abs(y)>1.4*abs(x) and abs(y)>1:
        return "主要运动点由"+("上向下" if y>0 else "下向上")+"移动"
    return ""


def hint(frames,question,group):
    if group=="direction":
        clue=evidence(tracks(frames),question)
        prompt="以屏幕为参照，对比同一物体最初、中间、最后的位置与大小。区分镜头移动和主体移动，按问题指定的方向描述。"
        if clue:
            prompt+=f"光流估计为“{clue}”。仅在匹配所问对象时参考。"
        return prompt
    prompt=("按拍摄顺序，分别说出前面和后面发生的两件具体的事，说明谁对什么做了什么。"
            if group=="order" else "对照最早和最晚的画面，说清楚所问对象由什么状态变成什么状态，避免解释变化原因。")
    if re.search("亮度|变暗|变亮|明暗",question):
        start,end=(float(np.asarray(im.convert("L")).mean()) for im in (frames[0],frames[-1]))
        if abs(start-end)>=12:
            prompt+=f"整幅画面平均亮度由{start:.0f}变为{end:.0f}（越大越亮），请核对局部。"
    return prompt


def camera_note(question,guide,answer):
    """Explain apparent background motion. Never edit or re-score the generated answer."""
    if "光流估计为" not in guide or not re.search("镜头|相机|摄影机",question):
        return ""
    pan=re.search("背景大致向([左右])移动",guide)
    if pan and re.search("平移|向哪|哪一侧|往哪",question):
        background=pan[1]
        direction="右" if background=="左" else "左"
        if direction in answer and background not in answer:
            return ""
        return f"方向复核：背景整体向{background}，若背景固定，相机更可能向{direction}平移。可点击首尾帧核对。"
    near="纹理向外扩张" in guide
    far="纹理向内收缩" in guide
    if near or far:
        if re.search("靠近|接近|变近|拉近|推近|向前" if near else "远离|变远|拉远|后退|向后",answer):
            return ""
        observed="向外扩张" if near else "向内收缩"
        distance="拉近" if near else "拉远"
        return f"距离复核：可追踪的纹理{observed}，可能在{distance}。变焦也会产生相似效果，请对照首尾帧。"
    return ""
