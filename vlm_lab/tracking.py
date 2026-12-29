"""Question-guided tracking of a colored compact object in screen coordinates."""
import math
import re
import numpy as np

HUE={"红":0,"橙":16,"棕":14,"褐":14,"黄":30,"绿":60,"青":89,"蓝":114,"紫":142,"粉":166,"灰":None}
SHAPES={"立方体":"cube","方块":"cube","正方体":"cube","方盒":"cube","圆柱体":"cylinder","圆柱":"cylinder",
        "小球":"sphere","球体":"sphere","圆球":"sphere","球":"sphere","物体":"object","目标":"object"}
PATTERN=re.compile("(["+"".join(HUE)+"])(?:色)?的?("+"|".join(SHAPES)+")")
DIR=("静止","右上","右下","左下","左上","向右","向下","向左","向上")


def request(question):
    matches=PATTERN.findall(question)
    if len(matches)!=1 or not re.search("方向|[朝向往]哪|哪一侧|动没动|移动了吗|静止",question):
        return None
    if re.search("时针|旋转|先后|几次|几秒|时候|碰|靠近|远离|相对|第[一二两三四]|最快|为什么|原因|沿途|经过|比较|然后|之后|之前|最后|开始|同时|位置|背景|大小|镜头|速度|轨迹|几[个只]|还有|分别|并且|以及|哪.*和|和.*哪",question):
        return None
    color,noun=matches[0]
    return color,SHAPES[noun]


def patches(frame,color,shape):
    import cv2
    img=np.asarray(frame.convert("RGB"))
    h,w=img.shape[:2]
    if max(h,w)>512:
        scale=512/max(h,w)
        img=cv2.resize(img,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        h,w=img.shape[:2]
    hue,s,v=cv2.cvtColor(img,cv2.COLOR_RGB2HSV).astype(np.float32).transpose(2,0,1)
    mid=HUE[color]
    if mid is None:
        mask=(s<40)&(v<min(126,np.median(v)*.81))&(v>=16)
    else:
        d=abs(hue-mid)
        gate=9 if mid in (0,14,16,30) else 15
        mask=(np.minimum(d,180-d)<=gate)&(s>52)&(v>20)
    k=np.ones((3,3),np.uint8)
    clean=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,k)
    clean=cv2.morphologyEx(clean,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(clean,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in contours:
        x,y,a,b=cv2.boundingRect(c)
        area=cv2.contourArea(c)
        if min(a,b)<5 or not .00055<area/(w*h)<.28 or max(a/b,b/a)>2.65:
            continue
        hull=cv2.convexHull(c)
        perimeter=cv2.arcLength(hull,True)
        circle=min(1.,4.*math.pi*cv2.contourArea(hull)/max(perimeter**2,1.))
        fullness=area/(a*b)
        ratio=min(a/b,b/a)
        edge=int(x<=1 or y<=1 or x+a>=w-1 or y+b>=h-1)
        quality=.8*ratio+.6*min(1.,fullness/.7)-.55*edge
        if shape=="sphere":
            quality+=2.5*(circle-.87)+.55*(ratio-.9)-max(0.,fullness-.82)*3
        elif shape=="cube":
            quality+=2.*(.88-circle)
        elif shape=="cylinder":
            quality+=.75*min(1.,b/a-.4)
        out.append([round((x+a*.5)/w,6),round((y+b*.5)/h,6),round(a/w,6),round(b/h,6),round(quality,5)])
    return sorted(out,key=lambda p:-p[-1])[:10]


def link(sequence):
    tracks=[]
    for i,values in enumerate(sequence):
        pairs=[]
        for j,t in enumerate(tracks):
            gap=i-t[-1][0]
            if gap>3:
                continue
            _,x,y,w,h,_=t[-1]
            vx=vy=0.
            if len(t)>1:
                k,xx,yy=t[-2][:3]
                vx,vy=(x-xx)/(i-gap-k),(y-yy)/(i-gap-k)
            for k,(u,v,a,b,q) in enumerate(values):
                size=max(.04,math.sqrt(w*h))
                d=math.hypot(u-x,v-y)
                dist=math.hypot(u-x-vx*gap,v-y-vy*gap)
                scale=abs(math.log(a*b/(w*h)))
                if d>max(.24,3.7*size)*gap or scale>1.6:
                    continue
                cost=.7*min(dist,1.3*d)/size/gap+.6*scale+.12*gap-.07*q
                pairs.append((cost,j,k))
        used,assigned=set(),set()
        for _,j,k in sorted(pairs):
            if j not in assigned and k not in used:
                tracks[j].append([i,*values[k]])
                used.add(k)
                assigned.add(j)
        for k,p in enumerate(values):
            if k not in used:
                tracks.append([[i,*p]])
    return tracks


def heading(dx,dy,scale):
    if math.hypot(dx,dy)<max(.016,.31*scale):
        return 0
    if abs(dy)<max(.009,.08*abs(dx)):
        return 5 if dx>0 else 7
    if abs(dx)<max(.009,.08*abs(dy)):
        return 6 if dy>0 else 8
    return (1 if dy<0 else 2) if dx>0 else (4 if dy<0 else 3)


def summarize(t,n):
    arr=np.asarray(t)
    indices,x,y,w,h,q=arr.T
    width=float(np.median(np.sqrt(w*h)))
    d=np.hypot(np.diff(x),np.diff(y))
    dx,dy=float(x[-1]-x[0]),float(y[-1]-y[0])
    net=math.hypot(dx,dy)
    straight=float(net/(d.sum()+.0001))
    stability=float(np.median(q))
    score=stability+.75*len(t)/n+.35*(indices[-1]-indices[0])/(n-1)-.25*float(np.std(q))
    if net>.4*width:
        score-=.45*(1-straight)
    code=heading(dx,dy,width)
    return dict(value=code,score=round(float(score),4),track=t,dx=round(dx,5),dy=round(dy,5),
                straight=round(straight,4),scale=round(width,5))


def decide(sequence):
    n=len(sequence)
    valid=[summarize(t,n) for t in link(sequence) if len(t)>=max(3,math.ceil(n*.33))]
    valid.sort(key=lambda r:-r["score"])
    if not valid:
        return None
    best=valid[0]
    rival=next((z for z in valid if z["value"]!=best["value"]),None)
    gap=best["score"]-rival["score"] if rival else 10.
    good=best["score"]>=1.45 and gap>.15
    if best["value"]==0:
        good=good and len(best["track"])>=n*.58
    else:
        good=good and best["straight"]>.54
    return dict(**best,gap=round(gap,4),use=bool(good))


def track(frames,question):
    spec=request(question)
    if spec is None or len(frames)<4:
        return None
    return decide([patches(f,*spec) for f in frames])
