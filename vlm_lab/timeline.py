"""Keep temporal reference frames and report retrieval peaks on the ORIGINAL clock."""
import re
import numpy as np

from .question_frames import BUDGET
from .studio_io import InvalidMedia


def time_query(text):
    return bool(re.search(r"什么时候|哪[个一段些几]*时[刻间候段]|哪一?[段秒帧]|第几[秒帧]|几分几秒|"
                          r"多久|开头|结尾|中段|全程|时间[点段]|何时|出现时间|"
                          r"\b(when|at what (time|moment)|which (part|moment|segment))\b",text,re.I))


def timeline(scores,motion,times):
    raw=np.asarray(scores,dtype=float)
    change=np.asarray(motion,dtype=float)
    t=np.asarray(times,dtype=float)
    if (raw.ndim!=1 or len(raw)<BUDGET or change.shape!=raw.shape or t.shape!=raw.shape
            or not np.isfinite([raw,change,t]).all() or (change<0).any() or (np.diff(t)<=0).any()):
        raise InvalidMedia("时段匹配需要至少八个不同的预览时刻。")
    clock=(t-t[0])/(t[-1]-t[0])
    def normalize(x):
        return (x-x.mean())/(x.std()+1.e-7)
    flat=np.ptp(raw)<1.e-7
    s=normalize(raw)+.6*normalize(np.log1p(change))
    s+=np.convolve(np.pad(s,2,mode="edge"),np.ones(5)/5,mode="valid")
    picked={}
    for j,part in enumerate(np.array_split(np.arange(len(t)),4)):
        anchor=int(part[0] if j==0 else part[-1] if j==3 else part[len(part)//2])
        picked[anchor]="时间参照"
        rest=part[part!=anchor]
        peak=rest[np.argmax(s[rest])] if not flat else rest[np.argmax(abs(rest-anchor))]
        picked[int(peak)]="动作匹配" if not flat else "时间参照"
    if flat:
        picked={int(i):"时间参照" for i in np.linspace(0,len(t)-1,BUDGET).round()}
    # Scores use all evenly spaced previews, not the density of selected frames.
    bands=[]
    for j in range(3):
        part=np.flatnonzero(np.minimum(2,(clock*3).astype(int))==j)
        if not len(part):
            bands.append(None)
            continue
        k=(len(part)+2)//3
        bands.append(float(np.sort(raw[part])[-k:].mean()))
    spread=float(raw.std())
    peak=None if spread<.008 or None in bands else int(np.argmax(bands))
    timespan=float(t[-1]-t[0])
    chosen=sorted(picked)
    return dict(picks=chosen,reasons=[picked[i] for i in chosen],peak=peak,
                bands=[round(x,7) if x is not None else None for x in bands],
                spread=round(spread,7),duration=round(timespan,5))


def time_note(info):
    duration=info["duration"]
    peak=info["peak"]
    if peak is None:
        clue="图文匹配在不同时段没有可靠的集中信号。请核对动作是否贯穿全程。"
    else:
        phase=("开头","中段","结尾")[peak]
        clue=(f"完整时间轴的检索结果显示，题中动作在{phase}的画面匹配最强"
              f"（约 {duration*peak/3:.1f} 至 {duration*(peak+1)/3:.1f} 秒）。")
    return (f"视频总长约 {duration:.1f} 秒。每四分之一时段有一张参照帧和一张问题相关帧。"
            +clue+"这是画面相似度线索，请用实际动作核对。不要按帧数推断持续时间。")
