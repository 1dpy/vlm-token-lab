"""A small, option-order-independent temporal readout for four coarse intervals."""
from functools import lru_cache
import re

import numpy as np

LABELS=("开头","中段","结尾","全程")
# These are semantic interval names, never letters tied to a particular dataset.
TERMS=(r"\bbeginning\b|\bstart\b|开头|开始|前段|前期",
       r"\bmiddle\b|中间|中段|中期",
       r"\bend\b|结尾|最后|末尾|尾声|末段|后期",
       r"\bthroughout\b|\bentire time\b|全程|整个视频|从头到尾")
OPTION=re.compile(r"(?:^|\s)([A-D])[.．、)）]\s*",re.I)


def option_order(question):
    matches=list(OPTION.finditer(question))
    if not matches:
        return None
    if len(matches)!=4:
        return ()
    order=[""]*4
    for j,m in enumerate(matches):
        part=question[m.end():matches[j+1].start() if j+1<len(matches) else len(question)]
        slots=[i for i,t in enumerate(TERMS) if re.search(t,part,re.I)]
        if len(slots)!=1 or order[slots[0]]:
            return ()
        order[slots[0]]=m[1].upper()
    return tuple(order) if sorted(order)==list("ABCD") else ()


def asks_interval(question):
    """Leave 'who', duration, exact timestamps and ordering requests to standard QA."""
    if option_order(question)==():
        return False
    q=OPTION.split(question)[0]
    if re.search(r"几秒|几分|多久|多少秒|持续|次数|几次|先后|之前|之后|谁|为什么|什么颜色|对比|区别|有什么不同|"
                 r"\b(how long|how many|seconds?|before|after|who|why)\b",q,re.I):
        return False
    return bool(re.search(r"什么时候|哪个时段|哪一段|哪段|何时|在哪个阶段|开头.*还是.*结尾|"
                          r"\b(when|at what (moment|time)|which (part|segment))\b",q,re.I))


def temporal_inputs(scores,motion,times):
    """Context on the preview clock, with no reference spans or question choices."""
    raw=np.asarray(scores,dtype=float)
    t=np.asarray(times,dtype=float)
    motion=np.asarray(motion,dtype=float)
    if (raw.ndim!=1 or len(raw)<8 or raw.shape!=t.shape or raw.shape!=motion.shape or
            not np.isfinite([raw,motion,t]).all() or np.any(np.diff(t)<=0) or min(motion)<0):
        raise ValueError("Invalid timeline")
    clock=(t-t[0])/(t[-1]-t[0])
    bins=np.minimum(2,(clock*3).astype(int))
    if len(set(bins))<3:
        return None
    def z(v):
        return (v-v.mean())/(v.std()+1.e-7)
    semantic=z(raw)
    activity=z(np.log1p(motion))
    bands=[]
    for j in range(3):
        group=semantic[bins==j]
        k=(len(group)+2)//3
        bands.append([float(group.mean()),float(np.mean(np.sort(group)[-k:])),
                      float(np.mean(activity[bins==j]))])
    return dict(bands=bands,spread=float(raw.std()),level=float(raw.mean()))


def features(info,vote=None):
    # One shared set of local weights. Last class ('throughout') is the reference.
    values=np.array(info["bands"])
    centered=values-values.mean(0)
    shared=np.repeat([[1.,np.clip((info["spread"]-.012)*100,-3,3),
                       np.clip((info["level"]-.10)*20,-3,3)]],3,axis=0)
    local=np.column_stack([shared,centered])
    design=np.vstack([local,np.zeros(local.shape[1])])
    # A single model vote may support a local class or sustained activity.
    return np.column_stack([design,2.*(np.arange(4)==vote) if vote is not None else np.zeros(4)])


def fit(examples):
    """Ridge-regularized softmax. Only called on development examples."""
    x=np.stack([features(info,vote) for info,vote,_ in examples])
    y=np.eye(4)[[truth for _,_,truth in examples]]
    w=np.zeros(x.shape[-1])
    reg=3.
    for _ in range(35):
        logits=x@w
        p=np.exp(logits-logits.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        grad=np.einsum("ni,nij->j",p-y,x)+reg*w
        mu=(p[:,:,None]*x).sum(1)
        h=np.einsum("ni,nij,nik->jk",p,x,x)-mu.T@mu+reg*np.eye(len(w))
        step=np.linalg.solve(h,grad)
        w-=step
        if np.max(np.abs(step))<1.e-10:
            break
    return w.round(10).tolist()


def decide(info,vote,weights):
    return int(np.argmax(features(info,vote)@weights))


@lru_cache(maxsize=1)
def weights():
    from .vote_results import calibration
    from .timeline_results import ROOT, load
    dev=load(ROOT/"dev.jsonl")
    return calibration(dev,{r["row"]:r for r in dev})["joint"]


def internal_question(question):
    if option_order(question):
        return question+"\n请根据视频只回答正确选项的英文字母。"
    return (question+"\n请判断题中动作在视频的哪个时段出现？"
            "\nA. 开头\nB. 中段\nC. 结尾\nD. 全程\n请根据视频只回答正确选项的英文字母。")


def render_answer(question,index,duration):
    order=option_order(question)
    if order:
        return order[index]
    if index==3:
        return "这个动作可能贯穿整个片段。可以点击下方的时间参照帧核对。"
    left=duration*index/3
    right=duration*(index+1)/3
    return f"这个动作最可能出现在视频{LABELS[index]}，约在 {left:.1f} 到 {right:.1f} 秒之间。"
