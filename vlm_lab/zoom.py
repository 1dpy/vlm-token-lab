"""A bounded second look at full-resolution crops, all coordinates relative to the current view."""
import math
import numpy as np

from .grounding import SIDES, iou
from .instances import area, distinct, individual
from .visual_help import absolute_box, crop_image


def square(x,y,width):
    l=min(max(0.,x-width/2),1.-width)
    t=min(max(0.,y-width/2),1.-width)
    return [l,t,l+width,t+width]


def windows(items, zone=(), exhaustive=False):
    """Zoom around small hypotheses. When asked, cover all four overlapping corners."""
    if zone:
        return [square((zone[0]+.5)/3,(zone[1]+.5)/3,.55)]
    grid=[square(x,y,.59) for y in (0.,1.) for x in (0.,1.)]
    if exhaustive or not items or items[0][0]<.2:
        return grid
    tiles=[]
    for s,b in items[:8]:
        x,y,u,v=b
        if s<max(.15,.36*items[0][0]) or max(u-x,v-y)>.52:
            continue
        side=max(.38,min(.80,1.65*max(u-x,v-y)))
        crop=square((x+u)/2,(y+v)/2,side)
        if all(iou(crop,t)<.42 for t in tiles):
            tiles.append(crop)
        if len(tiles)==2:
            break
    return tiles


def remap(items,tile):
    """Reject partial detections truncated by interior seams, not real image edges."""
    result=[]
    for score,box in distinct(items,.19):
        if any((box[j]<.012 and tile[j]>.001) or
               (box[j+2]>.988 and tile[j+2]<.999) for j in (0,1)):
            continue
        result.append((score,absolute_box(box,tile)))
    return result


def proposals(detector,image,noun,full=None,zone=(),exhaustive=False):
    full=detector.detect(image,noun) if full is None else full
    coarse=distinct(full)
    views=[]
    if min(image.size)>=32:
        for tile in windows(individual(coarse) or coarse,zone,exhaustive):
            patch,actual=crop_image(image,tile)
            zoomed=detector.detect(patch,noun)
            views.append(dict(window=actual,items=remap(zoomed,actual)))
    return dict(full=coarse,views=views)


def candidates(proposals,zoom=True):
    coarse=proposals["full"]
    extra=distinct([p for view in proposals["views"] for p in view["items"]]) if zoom else []
    combined=[]
    for score,b in coarse:
        match=max(extra,key=lambda p:iou(b,p[1]),default=None)
        if match and iou(b,match[1])>=.45:
            s,local=match
            alpha=.33 if area(b)<.08 else .16
            b=[(1-alpha)*a+alpha*c for a,c in zip(b,local)]
            score+=.2*(1-score)*s
        combined.append((score,b))
    for score,b in extra:
        if score>=.24 and not any(iou(b,c)>.32 for _,c in coarse):
            combined.append((.76*score,b))
    ranked=distinct(combined)
    return (individual(ranked) or ranked[:1])[:10]


def region(image,box,pad=.0):
    x,y,u,v=box
    w,h=image.size
    dx,dy=(u-x)*pad,(v-y)*pad
    return image.crop((max(0,int(w*(x-dx))),max(0,int(h*(y-dy))),
                       min(w,math.ceil(w*(u+dx))),min(h,math.ceil(h*(v+dy)))))


HUES={"red":0,"orange":30,"yellow":55,"green":115,"blue":220,"purple":278,"pink":332,"brown":26}
TOP={"shirt","top","jacket","coat","t-shirt","sweater","hoodie","suit","tank top","uniform","tie"}
HEAD={"hat","cap","helmet","glasses","sunglasses"}


def color_ratio(patch,hue,clothes=""):
    """A weak HSV cue, measured on the indicated part of a person."""
    if not hue:
        return 0.
    hsv=np.asarray(patch.resize((48,64)).convert("HSV"),dtype=float)/255
    if clothes in HEAD:
        hsv=hsv[:18,6:-6]
    elif clothes in TOP:
        hsv=hsv[11:37,9:-9]
    elif clothes in ("pants","shorts","jeans","skirt"):
        hsv=hsv[33:58,8:-8]
    else:
        hsv=hsv[6:-6,5:-5]
    h,s,v=hsv.transpose((2,0,1))
    if hue=="white":
        mask=(v>.74)&(s<.22)
    elif hue=="black":
        mask=v<.25
    elif hue=="gray":
        mask=(s<.2)&(v>=.25)&(v<=.74)
    else:
        d=np.abs(h*360-HUES[hue])
        mask=(np.minimum(d,360-d)<(32 if hue in ("blue","green") else 21))&(s>.28)&(v>.18)
        if hue=="brown":
            mask&=v<.68
        if hue=="pink":
            mask&=v>.55
    return float(mask.mean())


def texts(desc):
    return ["a photo of a "+desc.phrase, "a photo of a "+desc.noun.phrase]


def measure(image,items,desc,matcher,cache):
    """Encode both the object and a wider view for actions involving other items."""
    if not items:
        return []
    boxes=[tuple(b) for _,b in items]
    crops=cache.setdefault("crops",{})
    embeddings=cache.setdefault("embeddings",{})
    words=cache.setdefault("words",{})
    for key in boxes:
        if key not in crops:
            crops[key]=region(image,key)
    if matcher is not None:
        needed=[(b,pad) for b in boxes for pad in (0.,.22) if (b,pad) not in embeddings]
        if needed:
            images=[crops[b] if pad==0 else region(image,b,pad) for b,pad in needed]
            embeddings.update(zip(needed,matcher.images(images),strict=True))
        labels=texts(desc)
        missing=[k for k in labels if k not in words]
        if missing:
            words.update(zip(missing,matcher.texts(missing),strict=True))
        attr,neutral=[words[k] for k in labels]
    rows=[]
    for (confidence,_),box in zip(items,boxes):
        detail=context=generic=0.
        if matcher is not None:
            detail=float(embeddings[box,0.]@attr)
            context=float(embeddings[box,.22]@attr)
            generic=float(embeddings[box,0.]@neutral)
        rows.append(dict(box=list(box),confidence=confidence,detail=detail,context=context,generic=generic,
                         color=color_ratio(crops[box],desc.hue,desc.clothing)))
    return rows


def score(row,desc):
    # Clothes need a tighter comparison with an unqualified person. For actions
    # with props, preserve context and prefer credible person detections.
    if desc.activity:
        w,g,c,h=.35,.50,.06,.05
    elif desc.clothing:
        w,g,c,h=.18,.75,.02,.04
    else:
        w,g,c,h=.10,.50,.02,.08
    semantic=(1-w)*row["detail"]+w*row["context"]-g*row["generic"]
    return semantic+c*row["confidence"]+h*math.sqrt(row["color"])


def select(rows,desc):
    if not rows:
        return []
    def priority(row):
        value=score(row,desc)
        b=row["box"]
        if desc.side:
            j,sign=SIDES[desc.side]
            value+=.08*sign*((b[j]+b[j+2])/2-.5)
        if desc.zone:
            value-=.06*sum(max(0,abs(1.5*(b[j]+b[j+2])-desc.zone[j]-.5)-.5) for j in (0,1))
        return value
    return sorted(rows,key=priority,reverse=True)


def trace(boxes,views,roi=None):
    for box in boxes:
        box["windows"]=[absolute_box(view["window"],roi) for view in views]
    return boxes


def needs_zone(boxes,zone):
    if not zone:
        return False
    if not boxes:
        return True
    first=boxes[0]
    b=first["box"]
    return (area(b)<.055 or first["score"]<.35 or
            any(abs(1.5*(b[j]+b[j+2])-zone[j]-.5)>.5 for j in (0,1)))


def zone_result(tiny,base,request,views,roi=None):
    from .instances import agreement,resolve
    coarse=agreement(tiny,base)
    refined=candidates(dict(full=coarse,views=views))
    boxes=resolve(refined,[],request,roi)
    if not boxes:
        boxes=resolve(tiny,base,request,roi)
    for box in boxes:
        box["detector"]="grounding-dino-pair" if base else "grounding-dino-tiny"
    return trace(boxes,views,roi)


def reconcile(primary,local,scores=None):
    """Preserve the global choice unless the cropped evidence favors its rival."""
    from .verify_crop import prefer_local
    if not primary or not local:
        return primary or local
    best=dict(primary[0],text=local[0].get("text",""),noun=local[0]["noun"],route="原图",windows=local[0]["windows"],
              evidence=local[0]["evidence"])
    if not best.get("detector"):
        best["detector"]="qwen-attribute"
    if iou(best["box"],local[0]["box"])>=.50:
        return [dict(best,route="原图与局部一致")]
    pair=[best,dict(local[0],route="局部复查")]
    if scores:
        for b,s in zip(pair,scores,strict=True):
            b["verification"]=round(float(s),4)
        if prefer_local(scores):
            pair.reverse()
    return pair


def locate(image,proposal,desc,matcher,cache,roi=None):
    items=candidates(proposal)
    rows=measure(image,items,desc,matcher,cache)
    ranked=select(rows,desc)
    if not ranked or ranked[0]["confidence"]<.17:
        return []
    best=ranked[0]
    return trace([dict(text=desc.label,noun=desc.noun.name,box=absolute_box(best["box"],roi),
                       source="model",detector="grounding-dino-attribute",score=round(best["confidence"],5),
                       evidence=dict(color=desc.hue,clothing=desc.clothing,activity=desc.activity,
                                     matched=matcher is not None,alternatives=len(rows),
                                     close=len(rows)>1 and abs(score(best,desc)-score(ranked[1],desc))<.004))],
                 proposal["views"],roi)
