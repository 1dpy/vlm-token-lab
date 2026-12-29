"""Preserve the chronological order of sparse observations for open Mandarin questions."""
import re

import numpy as np
from PIL import Image,ImageOps

DIRECTION=re.compile(r"方向|朝哪|往哪|向哪|移向|哪边|转动|顺时针|逆时针|相对|平移|飞到|位置怎么|距离怎么|哪一侧")
ORDER=re.compile(r"先后|先.*(?:再|后|接着)|先.*又|顺序|依次|最开始|一开始|最初|起初|后来|前后|从.*变成|最后")
CHANGE=re.compile(r"颜色.*[变到]|(?:发生|有什么|怎么|什么|如何|怎样|有何|出了).*变|变[成化]|怎么形成|怎么了|出现了什么|发生了什么")
EXCLUDE=re.compile(r"多少秒|几秒|第几|何时|什么时候|哪一段|几次|多少次|哪个时段|时间点|几分")


def category(question):
    if EXCLUDE.search(question):
        return None
    if DIRECTION.search(question):
        return "direction"
    if ORDER.search(question):
        return "order"
    if CHANGE.search(question):
        return "change"
    return None


def route(question,variant):
    flag=category(question)
    if variant in ("strip","motion"):
        return bool(flag)
    raise ValueError("Unknown video condition")


def policy(question):
    group=category(question)
    if group=="direction":
        return "motion"
    if group in ("order","change"):
        return "strip"
    return "base"


def pick(times):
    if len(times)<4 or not np.isfinite(times).all() or (np.diff(times)<=0).any():
        raise ValueError("Need at least four increasing sample times")
    n=min(6,len(times))
    anchors=np.linspace(times[0],times[-1],n)
    chosen=[0]
    for j,t in enumerate(anchors[1:-1],1):
        k=min(range(chosen[-1]+1,len(times)-(n-1-j)),key=lambda i:abs(times[i]-t))
        chosen.append(k)
    return chosen+[len(times)-1]


def panel(frames,indices):
    """Use row-major order with dark separators. Do not stretch portrait footage."""
    if len(indices) not in (4,5,6):
        raise ValueError("Unsupported storyboard size")
    w,h=frames[0].size
    cols=2 if len(indices)==4 or w/h>1.28 else 3
    rows=(len(indices)+cols-1)//cols
    width,height=(490,282) if cols==2 else (308,422)
    canvas=Image.new("RGB",(width*cols,height*rows),(29,34,38))
    for slot,i in enumerate(indices):
        img=ImageOps.contain(frames[i].convert("RGB"),(width-6,height-6))
        canvas.paste(img,(width*(slot%cols)+(width-img.width)//2,height*(slot//cols)+(height-img.height)//2))
    return canvas,rows,cols


def prepare_views(frames,times,question,variant):
    if not route(question,variant):
        return "video",frames,times,""
    if variant=="motion":
        from .flow import hint
        return "video",frames,times,hint(frames,question,category(question))
    indices=pick(times)
    sheet,rows,cols=panel(frames,indices)
    order="、".join(f"{times[i]:.2f}" for i in indices)
    notes=(f"这是同一段无声视频的{len(indices)}个时刻，分成{rows}行、每行{cols}格。"
           f"按从左到右、再从上到下的顺序，时间依次为{order}秒。"
           "请对照第一格和最后一格，核实中间发生的变化。只回答问题，不提拼图和格子。")
    return "image",[sheet],[0.],notes
