"""Replayable first-display study. Only reads the isolated public study gallery."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from . import library_conditions as cc, library_rerank as rr
from .library import query_text
from .library_abstain_eval import timed
from .library_conditions_data import ROOT, ALBUM, MANIFEST, TOPICS, attach
from .library_expand_eval import save
from .library_match import verify

CASES = ROOT/"cases"
AXES = ("object", "color", "action", "scene")


def signature():
    h = sha256(MANIFEST.read_text(encoding="utf8").encode())
    for m in ("library_conditions", "library_conditions_data", "library_conditions_eval",
              "library_conditions_check", "library_rerank", "library_match", "library_memory",
              "library_http", "library_photos", "library", "library_ask_data"):
        h.update(Path(__file__).with_name(m+".py").read_text(encoding="utf8").encode())
    return h.hexdigest()


def manifest():
    doc = json.loads(MANIFEST.read_bytes())
    groups, cases = doc["gallery"], doc["cases"]
    assert list(groups) == list(TOPICS)
    ids = [n for g in groups.values() for n in g["ids"]]
    assert len(ids) == len(set(ids)) and all(n.isdigit() for n in ids)
    assert len(cases) == len({query_text(c["q"]) for c in cases}) == 168
    assert len({c["target"] for c in cases if c["target"]}) == 88
    for i, c in enumerate(cases):
        if i < 128:
            assert c["group"] == ("positive", "hard")[i%2]
            assert c["axis"] == AXES[(i//2)%4] and c["topic"] == TOPICS[i//32]
            assert c["pair"] == i//2 and c["ref"] in groups[c["topic"]]["ids"]
            assert c["target"] == ("" if i%2 else c["ref"])
            assert c["ref"] == cases[i//2*2]["ref"]
        elif i < 152:
            assert c["topic"] == TOPICS[(i-128)//6] and c["target"] in groups[c["topic"]]["ids"]
            assert c["group"] == ("soft_true", "soft_wrong")[i%2]
        else:
            assert c["group"] == "absent" and not c["target"]
    return groups, cases


def photo_check(groups):
    assert json.loads((ROOT/"gallery.json").read_bytes()) == groups
    for v in groups.values():
        pairs = [(n, sha256((ALBUM/(n+".jpg")).read_bytes()).hexdigest()) for n in v["ids"]]
        assert sha256(json.dumps(pairs).encode()).hexdigest() == v["fingerprint"]


def peak():
    import torch
    return round(torch.cuda.max_memory_allocated()/2**20, 2)


def position(items, target):
    return next((i for i,r in enumerate(items,1) if r["name"] == target+".jpg"), 0)


def measure(lib, q, target="", interactive=False):
    import torch
    lib.reranker.memo.clear()
    lib.queries.clear()
    torch.cuda.reset_peak_memory_stats()
    base, quick = timed(lambda:lib.search(q,"album","",0,recall=True))
    rows = base["items"]
    hints, parts = cc.plan(q)
    assert base["needle"] == hints.main and len(rows) <= 8
    quick_peak = peak()
    lib.queries.clear()
    strict, strict_ms = timed(lambda:lib.search(q,"album","",0,mode="strict",recall=True))
    torch.cuda.reset_peak_memory_stats()
    (ranked, meta), whole_ms = timed(lambda:verify(lib, rows, hints.main))
    assert not meta["cache"] and meta["used"] == min(4,len(rows))
    if rows:
        assert not meta["reason"]
        scores = next(reversed(lib.reranker.memo.values()))
    else:
        scores = []
    whole_peak = peak()
    torch.cuda.reset_peak_memory_stats()
    (revised, weak, extra), cost = timed(lambda:cc.review(lib,rows,q,ranked,meta))
    add_peak = peak()
    assert extra["reason"] in {"", "skip"}
    assert extra["used"] <= 16 and extra["batches"] <= 4
    assert len(revised) == len(ranked) == len(rows)
    assert not meta["weak"] or weak
    rec = dict(n=len(rows), strict_n=strict["total"], strict_rank=position(strict["items"], target),
               initial=position(rows,target), sims=[x["similarity"] for x in rows],
               optional=bool(hints.optional), parts=[k for k,v in parts],
               scores=scores, order=[rows.index(x) for x in ranked], weak=meta["weak"],
               checks=extra["checks"], revised=[rows.index(x) for x in revised], folded=weak,
               quick_ms=quick, strict_ms=strict_ms, whole_ms=whole_ms, extra_ms=cost,
               quick_peak=quick_peak, whole_peak=whole_peak, extra_peak=add_peak, batches=extra["batches"])
    if extra["checks"]:
        (again, flag, repeat), cache_ms = timed(lambda:cc.review(lib,rows,q,ranked,meta))
        assert again == revised and flag == weak and repeat["cache"] and repeat["used"] == 0
        rec["cache_ms"] = cache_ms
    if interactive:
        print("明确描述", hints.main, "模糊线索", hints.optional or "无")
        print("分项", [t for _,t in parts])
        print("整句", "折叠" if meta["weak"] else "展示", [x["name"] for x in ranked])
        print("逐项", "折叠" if weak else "展示", [x["name"] for x in revised])
        print("触发", extra["batches"], "批次，增量", cost, "ms")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query", help="Only query the frozen public gallery")
    ap.add_argument("--index", action="store_true", help="Initialise a fresh study index")
    args = ap.parse_args()
    groups, cases = manifest()
    photo_check(groups)
    sig = signature()
    CASES.mkdir(exist_ok=True)
    done = {}
    for p in CASES.glob("*.json"):
        item = json.loads(p.read_bytes())
        i = item["i"]
        assert item.pop("sig") == sig and p.name == f"{i:03}.json" and 0<=i<len(cases)
        done[i] = item
    cost = ROOT/"cost.json"
    if args.query or len(done) < len(cases):
        import torch
        from PIL import Image
        from .studio import Studio
        lib = Studio().library
        start = time.perf_counter()
        lib.encoder()
        torch.cuda.synchronize()
        init = time.perf_counter()-start
        attach(lib, groups, args.index)
        (chat,reason), cold = timed(lambda:rr.qwen_engine(lib.app))
        if reason:
            raise RuntimeError(reason)
        toy = Image.new("RGB",(336,336),"gray")
        def warmup():
            rr.check_photos(chat, [toy]*4, "一张灰色照片")
            cc.grade(chat, [(toy, v) for v in ("一只猫","一张灰色的图片","树","白云")])
            lib.search("黄昏里的路灯","album","",0,recall=True)
        _, warm = timed(warmup)
        print("Qwen load",cold,"warm",warm,"resuming",len(done),flush=True)
        if args.query:
            measure(lib,args.query,interactive=True)
            return
        if not cost.exists():
            save(cost, dict(sig=sig,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                            encoder_s=round(init,3), qwen_ms=cold, warm_ms=warm, setup_peak=peak()))
        assert json.loads(cost.read_bytes())["sig"] == sig
        for i, c in enumerate(cases):
            if i not in done:
                rec = dict(i=i, **measure(lib,c["q"],c["target"]))
                save(CASES/f"{i:03}.json",dict(sig=sig, **rec))
                done[i] = rec
                if len(done)%8 == 0 or len(done)==1:
                    print("saved",len(done),flush=True)
    assert len(done)==len(cases)
    (ROOT/"results.jsonl").write_bytes(b"".join((json.dumps(done[i])+"\n").encode() for i in range(len(cases))))


if __name__ == "__main__":
    main()
