"""Offline, resumable region study. The application never loads these checkpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from . import library_region as region
from .library import photo, query_text
from .library_abstain_eval import timed
from .library_expand_eval import save
from .library_region_data import ALBUM, ROOT, MANIFEST, TOPICS, data

METHODS = ("global", "wide", "whole", "inside", "local")
FEATURE = ROOT/"features"
CASES = ROOT/"measured"


def signature():
    h = sha256(MANIFEST.read_text(encoding="utf8").encode())
    for item in ("library_region", "library_region_data", "library_region_eval",
                 "library_region_check", "grounding", "library", "library_photos",
                 "library_http", "question_frames", "library_ask_data"):
        h.update(Path(__file__).with_name(item+".py").read_text(encoding="utf8").encode())
    return h.hexdigest()


def manifest():
    doc = json.loads(MANIFEST.read_bytes())
    groups, cases = doc["gallery"], doc["cases"]
    assert list(groups) == list(TOPICS)
    names = [i for g in groups.values() for i in g["ids"]]
    assert len(names) == len(set(names)) and all(i.isdigit() for i in names)
    assert len({query_text(c["q"]) for c in cases}) == len(cases) == 152
    positive = [c["target"] for c in cases if c["target"]]
    assert len(positive) == len(set(positive)) == 128
    for i, c in enumerate(cases):
        if i < 128:
            assert c["topic"] == list(TOPICS)[i//32]
            assert c["target"] in groups[c["topic"]]["ids"]
            assert c["group"] == ("clear" if i%32 < 24 else "vague")
        else:
            assert not c["target"] and c["group"] == ("near" if i < 140 else "far")
        if "foil" in c:
            assert c["foil"] in names and c["foil"] != c["target"] and c["group"] == "clear"
    return groups, cases


def check_images(groups):
    assert json.loads((ROOT/"gallery.json").read_bytes()) == groups
    for g in groups.values():
        rows = [(n, sha256((ALBUM/(n+".jpg")).read_bytes()).hexdigest()) for n in g["ids"]]
        assert sha256(json.dumps(rows).encode()).hexdigest() == g["fingerprint"]


def build(lib, groups, sig):
    import torch
    from .grounding import Grounder
    FEATURE.mkdir(exist_ok=True)
    info = ROOT/"index-info.json"
    if not info.exists():
        torch.cuda.reset_peak_memory_stats()
        matcher, init = timed(lib.encoder)
        assert matcher.device == "cuda"
        _, base = timed(lambda: data.attach(lib, groups, True, ALBUM, ROOT))
        save(info, dict(sig=sig, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                        encoder_ms=init, base_ms=base, base_peak=peak()))
    else:
        data.attach(lib, groups, False, ALBUM, ROOT)
    index_info = json.loads(info.read_bytes())
    assert index_info["sig"] == sig
    bank, = lib.index.banks()
    todo = [(n, v) for n, v in zip(bank[5], bank[7]) if not (FEATURE/(n+".json")).exists()]
    if todo:
        matcher = lib.encoder()
        torch.cuda.reset_peak_memory_stats()
        detector, cold = timed(Grounder)
        texts, prompts = timed(lambda: region.prototypes(matcher))
        if "detector_ms" not in index_info:
            index_info.update(detector_ms=cold, prompts_ms=prompts, setup_peak=peak())
            save(info, index_info)
        for i, (name, vector) in enumerate(todo, 1):
            torch.cuda.reset_peak_memory_stats()
            result, ms = timed(lambda: region.describe(photo(ALBUM/name), vector, matcher, detector, texts))
            save(FEATURE/(name+".json"), dict(sig=sig, ms=ms, peak=peak(), **result))
            if i%16 == 0 or i == len(todo):
                print("indexed", i, "/", len(todo), flush=True)
    return bank, index_info


def peak():
    import torch
    return round(torch.cuda.max_memory_allocated()/2**20, 2)


def load(bank, info, sig):
    features = {n: json.loads((FEATURE/(n+".json")).read_bytes()) for n in bank[5]}
    assert all(v["sig"] == sig for v in features.values())
    rows = list(features.values())
    info = dict(info, photos=len(rows), boxes=sum(x["count"] for x in rows),
                any_box=sum(bool(x["count"]) for x in rows),
                local_ms=round(sum(x["ms"] for x in rows), 2),
                local_p90_ms=round(float(np.percentile([x["ms"] for x in rows], 90)), 2),
                region_peak=max([info["setup_peak"]]+[x["peak"] for x in rows]),
                local_bytes=len(json.dumps({k:v["local"] for k,v in features.items()},
                                           separators=(",", ":")).encode()))
    save(ROOT/"cost.json", info)
    return features


def run_query(lib, q, features, method):
    # One uncached text pass via the production entry point. Reuse it for the wider cutoff.
    lib.queries.clear()
    rows = lib.search(q, "album", "", 0)["items"]
    key = region.attribute(query_text(q))
    if not key or not rows:
        return rows, rows, 0.
    full, vec = lib.queries[query_text(q)]
    pool = lib.index.rank(full, "album", "", photo_vector=vec, mode="wide")
    for r in pool:
        r.update(thumb=lib.url("thumb", r["id"]), view=lib.url("view", r["id"]))
    start = time.perf_counter_ns()
    out = region.order(pool, rows, key, features, method)
    return out, pool, (time.perf_counter_ns()-start)/1e6


def lookup(items, target):
    return next((i for i, r in enumerate(items, 1) if r["name"] == target+".jpg"), 0)


def pair(bank, vec, features, key, target, foil):
    scores = np.einsum("ij,j->i", bank[7], vec)
    def value(name, method):
        item = name+".jpg"
        sim = round(float(scores[bank[5].index(item)]), 4)
        return sim + (region.delta({"name":item}, key, features, method) if method else 0.)
    return [round(value(target, m) - value(foil, m), 6) for m in (None, "whole", "local")]


def measure(lib, bank, features, case, i):
    import torch
    q = case["q"]
    target = case["target"]
    key = region.attribute(query_text(q))
    rec = dict(i=i, parsed=bool(key))
    schedule = (("global", "local", "base"), ("local", "base", "global"), ("base", "global", "local"),
                ("global", "base", "local"), ("local", "global", "base"), ("base", "local", "global"))
    for method in schedule[i%6]:
        torch.cuda.reset_peak_memory_stats()
        if method == "base":
            lib.queries.clear()
            response, elapsed = timed(lambda: lib.search(q, "album", "", 0))
            rec.update(base_ms=elapsed, base_peak=peak())
            continue
        (out, _, ms), elapsed = timed(lambda: run_query(lib, q, features, method))
        rec[method+"_ms"] = elapsed
        rec[method+"_peak"] = peak()
        if method == "global":
            rows = out
        else:
            local = out
            rec["rerank_ms"] = round(ms, 5)
    full, vec = lib.queries[query_text(q)]
    pool = lib.index.rank(full, "album", "", photo_vector=vec, mode="wide")
    for r in pool:
        r.update(thumb=lib.url("thumb", r["id"]), view=lib.url("view", r["id"]))
    assert pool[:len(rows)] == rows == response["items"]
    variants = [rows, pool, region.order(pool, rows, key, features, "whole"),
                region.order(rows, rows, key, features), local]
    assert local == region.order(pool, rows, key, features)
    assert all(len(x) == len(rows) for x in [variants[2], variants[3], local])
    rec.update(n=len(rows), m=len(pool), shown=len(local), changed=rows != local,
               ranks=[lookup(x, target) for x in variants] if target else [0]*len(variants))
    if target and key:
        rec["detected"] = key[0] in features[target+".jpg"]["local"]
    if "foil" in case:
        rec["pair"] = pair(bank, vec, features, key, target, case["foil"])
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", action="store_true", help="Build features in a separate process")
    ap.add_argument("--query", help="Inspect both orders on the public study gallery only")
    args = ap.parse_args()
    groups, cases = manifest()
    check_images(groups)
    sig = signature()
    from .studio import Studio
    lib = Studio().library
    if args.index:
        load(*build(lib, groups, sig), sig)
        return
    data.attach(lib, groups, False, ALBUM, ROOT)
    bank, = lib.index.banks()
    info = json.loads((ROOT/"index-info.json").read_bytes())
    assert info["sig"] == sig
    features = load(bank, info, sig)
    lib.encoder()
    if args.query:
        for method in ("global", "local"):
            results, _, _ = run_query(lib, args.query, features, method)
            print(method, [x["name"] for x in results])
        return
    CASES.mkdir(exist_ok=True)
    for text in ["一只在湖面游水的鸭子", "红色外套旁边有一把伞"]*2:
        run_query(lib, text, features, "local")
    results = []
    for i, c in enumerate(cases):
        path = CASES/f"{i:03}.json"
        if not path.exists():
            save(path, dict(sig=sig, **measure(lib, bank, features, c, i)))
            if (i+1)%16 == 0:
                print("saved", i+1, flush=True)
        rec = json.loads(path.read_bytes())
        assert rec.pop("sig") == sig and rec["i"] == i
        results.append(json.dumps(rec)+"\n")
    (ROOT/"results.jsonl").write_bytes("".join(results).encode())


if __name__ == "__main__":
    main()
