"""Graded replies and an opt-in second look, only for a live photo question."""
import re
import secrets
import time

import numpy as np

from . import library_ask as ask
from .library import InvalidMedia
from .library_photos import PRESETS

# First and second options, with negative forms consumed before positive matches.
PATTERNS = {
    "inside": (r"室内|屋里|屋内|房间里|家里|房子里", r"室外|户外|露天|外面|屋外|野外"),
    "people": (r"有人|看到人|有个?人|有几个人|有路人|有小孩", r"没(?:有|看到|看见)?人|无人|一个人也没有"),
    "water": (r"有水|水面|水里|湖面|海面|河面|江面|水边|海边|河边", r"没(?:有|看到|看见)?水面?|无水|陆地|岸上"),
    "shape": (r"横(?:着|图|屏|向|拍|版)?", r"竖(?:着|图|屏|向|拍|版)?"),
    "green": (r"绿(?:色)?", r"没(?:有|看到|看见)?(?:大片)?绿(?:色)?|绿色?(?:很少|不多)|很少"),
    "blue": (r"蓝(?:色)?", r"没(?:有|看到|看见)?(?:大片)?蓝(?:色)?|蓝色?(?:很少|不多)|很少"),
    "red": (r"红(?:色)?", r"没(?:有|看到|看见)?(?:大块)?红(?:色)?|红色?(?:很少|不多)|很少"),
    "light": (r"暗|黑乎乎|昏暗|夜里", r"亮|光线好"),
    "mono": (r"黑白|灰度", r"彩色|有颜色"),
}
SKIP = re.compile("记不清|不记得|想不起来|不知道|跳过|忘了|说不准|看不出|不清楚|不记得了|都不像|没印象|不回答|算了")
LOW = re.compile("可能|好像|似乎|也许|不太确定|不确定|有点像|没准|猜|隐约|印象中|大概")
MID = re.compile("应该|大概率|多半|八成|很可能|比较确定|更像")
AMBIGUOUS = re.compile("还是|或者|也可能|也许是.*也许|说不好|不一定|不敢说|不排除|并非|未必|不像|没法|分不清")
KEYS = [a.key for a in ask.AXES]


def parse(key, text):
    if not isinstance(key,str) or key not in PATTERNS or not isinstance(text,str) or len(text)>64:
        raise InvalidMedia("请简短回答当前问题。")
    s = re.sub(r"[\s，。！？,!?、]","",text)
    if SKIP.search(s):
        return dict(side=0, strength="skip")
    if not s or AMBIGUOUS.search(s):
        return None
    # Explicit doubt wins over a hedge of higher strength.
    strength = ("low" if "不确定" in s or "不太确定" in s else
                "likely" if MID.search(s) else "low" if LOW.search(s) else "sure")
    yes,no = PATTERNS[key]
    b = re.search(no,s)
    a = re.search(yes,re.sub(no,"",s))
    if a and b:
        return None
    if a or b:
        side = 1 if a else -1
        prefix = s[:(a or b).start()]
        if re.search(r"(?:不是|不在|不是在|不算|没有|并不|没|不)$",prefix):
            # A negative answer to a binary attribute need not imply its opposite.
            return None
    elif key in ("people","water","green","red","blue","mono") and re.fullmatch(
            r"(?:应该|大概率|可能|好像|肯定|大概)?(?:是的?|有的?|对的?|没有|没|无|不是|否|不对)(?:吧)?",s):
        side = -1 if re.search("没|无|不|否",s) else 1
    elif s in ("不确定","不太确定","不好说"):
        return dict(side=0,strength="skip")
    else:
        return None
    return dict(side=side,strength=strength)


def order(votes, side, strength, scores):
    if not side or strength=="skip":
        return list(range(len(votes)))
    if strength=="sure":
        return ask.order(votes,side)
    # Keep the prior order as a cost. A larger initial lead makes a swap harder.
    weight = {"likely":1.05,"low":.64}[strength]
    penalty = 0
    cost = []
    for i,s in enumerate(scores):
        penalty = max(penalty,min(2,50*(scores[0]-s)))
        cost.append(i+penalty)
    return sorted(range(len(votes)), key=lambda j:cost[j]-side*weight*votes[j])


def suggest(lib, rows, query, weak):
    if not ask.eligible(rows,query,weak):
        return []
    try:
        options = ask.choose(lib.index,rows,query,ask.prompts(lib))
        cards = ask.cards(options)
        # Verification can already have changed the order. Don't override that ranking
        # with the initial similarity when applying a tentative reply.
        scores = [r["similarity"] for r in rows]
        for card,(_,_,v) in zip(cards,options):
            for tier in ("likely","low"):
                card[tier] = dict(yesOrder=order(v,1,tier,scores),noOrder=order(v,-1,tier,scores))
        return cards
    except Exception as exc:
        print("Photo clarification:",type(exc).__name__,flush=True)
        return []


def pool(index, vector, source, mode, initial):
    """Bound image reads even for a large album. Keep the original source restriction."""
    floor,gap,_ = PRESETS[mode]
    cut = max(floor-.010,initial[0]["similarity"]-gap-.015)
    exclude = {r["id"] for r in initial}
    found = []
    for key,title,kind,duration,ids,names,_,bank in index.banks():
        if kind != "album" or source and key!=source:
            continue
        sims = np.einsum("ij,j->i",bank,vector)
        for j in np.flatnonzero(sims>=cut):
            if ids[j] not in exclude:
                found.append((float(sims[j]),ids[j],key,title,names[j]))
    found.sort(key=lambda a:-a[0])
    return [dict(id=i,src=k,kind="album",title=t,name=n,point=0,start=None,end=None,duration=0,
                 similarity=round(s,4)) for s,i,k,t,n in found[:24]]


def evidence(index, candidates, axis, probes):
    if not candidates:
        return []
    x = ask.measurements(index,[r["id"] for r in candidates],probes)
    if x is None:
        raise InvalidMedia("照片已更新，请重新搜索。")
    j = KEYS.index(axis)
    a = ask.AXES[j]
    v = np.where(x[:,j]>=a.high,1,np.where(x[:,j]<=a.low,-1,0))
    return (-v if axis in ("light","mono") else v).tolist()


def extra(votes,side,tier):
    if tier not in ("sure","likely") or not side:
        return []
    return [j for j,v in enumerate(votes) if v==side][:(2 if tier=="sure" else 1)]


def remember(lib, epoch, questions, matches, vec, key, mode):
    ticket = secrets.token_hex(16)
    with lib.lock:
        if epoch != lib.reply_epoch:
            return None
        lib.reply_context = (ticket,time.monotonic(),{c["key"] for c in questions},
                             [(r["id"],r["similarity"]) for r in matches],vec,key,mode)
    return ticket


def supplement(lib, data):
    begin = time.monotonic()
    axis,side,tier = data.get("axis"),data.get("side"),data.get("strength")
    with lib.lock:
        ctx = lib.reply_context
        if (not ctx or data.get("ticket")!=ctx[0] or begin-ctx[1]>600 or lib.job["active"]
                or not isinstance(axis,str) or axis not in ctx[2] or type(side) is not int
                or side not in (-1,1) or tier not in ("likely","sure")):
            raise InvalidMedia("这条线索不能补找，请重新搜索或换一条更确定的线索。")
    _,_,_,saved,vec,key,mode = ctx
    rows = [dict(id=i,similarity=s) for i,s in saved]
    candidates = pool(lib.index,vec,key,mode,rows)
    votes = evidence(lib.index,candidates,axis,lib.ask_probes)
    items = [candidates[j] for j in extra(votes,side,tier)]
    with lib.lock:
        if ctx is not lib.reply_context:
            raise InvalidMedia("搜索结果已变化，请重新搜索。")
    for item in items:
        item.update(thumb=lib.url("thumb",item["id"]),view=lib.url("view",item["id"]))
    return dict(items=items,ms=round((time.monotonic()-begin)*1000,2))
