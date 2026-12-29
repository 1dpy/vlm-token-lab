"""Use one of three paths: a measured change, supported visual matching, or the initial answer."""
from functools import lru_cache
import json
import re
import numpy as np

from .change_data import PUBLIC
from .change_track import score

BINARY = (("yes","no"),("是","否"),("是","不是"),("开","关"))
LAMP = re.compile(r"\b(lighting|light|lights|lamp|bulb|flashlight|lantern)\b|灯|照明")
POWER = re.compile(r"\b(electric|electrical|device|appliance|powered|machine|fan)\b|电器|设备")
ACTIVE = re.compile(r"\b(on|off|lit|switched|working|glowing|illuminated|powered)\b|亮|开启|打开|关闭|运转")
SUCCESS = re.compile(r"\b(worked|switched on|turned on|powered up|functioned)\b|正常工作|成功开启")
DENIAL = re.compile(r"\b(not|no|never|didn't|unable|failed)\b|无法|没有|未能")
ABSTRACT = re.compile(r"\b(why|reason|temperature|heat|electricity|connected|unplugged|"
                      r"plugged|failed|cannot|empty|order|orientation|count|times)\b|"
                      r"how (many|often)|原因|为什么|温度|通电|是否为空|次数|多少|顺序")


@lru_cache(maxsize=1)
def probes():
    from .change_train import train
    return train(json.loads((PUBLIC/"train.json").read_bytes()))


def route(stem,options):
    """Read meaning, never metadata, reference answers or option frequencies."""
    q = stem.strip().casefold()
    words = [v.strip().casefold().rstrip(" .!?。！？") for v in options]
    yes,no = -1,-1
    for a,b in BINARY:
        if a in words and b in words:
            yes,no = words.index(a),words.index(b)
            break
    kind = "light" if LAMP.search(q) else "device" if POWER.search(q) else None
    if kind and ACTIVE.search(q):
        if yes>=0:
            if re.search(r"\b(off|not|never)\b|没亮|关闭",q):
                yes,no = no,yes
            # A whole-clip change detector cannot decide an exact timestamp.
            if not re.search(r"\b(end|beginning|first|last|initially|finally)\b|开始|最后|结束",q):
                return dict(path=kind,on=yes,off=no)
        else:
            positive = [i for i,s in enumerate(words) if SUCCESS.search(s) and not DENIAL.search(s)]
            if len(positive)==1:
                return dict(path=kind,on=positive[0],off=-1)
    if (yes>=0 or ABSTRACT.search(q) or all(v.isnumeric() for v in words)
            or any(DENIAL.search(s) for s in words)):
        return dict(path="keep")
    return dict(path="visual")


def decide(rule,initial,observation=None,head=None):
    """Return scores, decision reason, and a proposal before the agreement check."""
    b = np.asarray(initial,float)
    if b.ndim!=1 or not 2<=b.size<=4 or not np.isfinite(b).all():
        raise ValueError("Bad first pass")
    path = rule["path"]
    original = b.tolist()
    if path=="keep":
        return dict(final=original,proposal=original,reason="unsupported")
    if path=="visual":
        x = np.asarray(observation,float)*100
        if x.shape!=(4,len(b)) or not np.isfinite(x).all() or np.max(np.abs(x))>100.001:
            raise ValueError("Bad visual evidence")
        v = x.max(0)
        candidate = v-v.mean()+.5*(b-b.mean())
        index = int(candidate.argmax())
        halves = x.reshape(2,2,-1).mean(axis=1)
        margins = halves[:,index]-np.delete(halves,index,axis=1).max(1)
        accept = float(min(margins))>0 and float(np.ptp(x.mean(0)))>.75
        return dict(final=candidate.tolist() if accept else original,proposal=candidate.tolist(),
                    margins=margins.tolist(),reason="agreement" if accept else "conflict")
    if path not in ("light","device") or not isinstance(observation,dict):
        raise ValueError("Unknown change detector")
    branch = (probes() if head is None else head)[path]
    p = score(branch["model"],observation["features"])
    idx = rule["on" if p>=.5 else "off"]
    if idx not in range(-1,len(b)):
        raise ValueError("Bad candidate index")
    # A probability-like cue from class-balanced development data is not a
    # calibrated posterior. Never assign the complement to one specific cause.
    proposal = b.copy()
    if idx>=0:
        proposal[idx] = max(proposal[idx],float(b.max())+abs(p-.5))
    if not branch["enabled"]:
        reason = "unreliable"
    elif idx<0:
        reason = "cause"
    elif abs(p-.5)<.18 or observation["coverage"]<.55:
        reason = "uncertain"
    else:
        reason = "change"
    return dict(final=proposal.tolist() if reason=="change" else original,
                proposal=proposal.tolist(),activation=p,reason=reason)


def visual(model,vectors,options):
    texts = model.texts([s.strip().lower() for s in options])
    return (vectors.astype(float)@texts.astype(float).T).tolist()
