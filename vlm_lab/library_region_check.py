"""Recompute the preregistered outcomes from public rank records, without models."""
import argparse
import json

import numpy as np

from .library_region_eval import METHODS, manifest, signature, ROOT, MANIFEST, TOPICS


def bootstrap(diff):
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(3427)
    reps = rng.choice(diff, (10000, len(diff))).mean(axis=1)
    return np.round(100*np.percentile(reps, [2.5, 97.5]), 2).tolist()


def group(rows):
    r = np.array([x["ranks"] for x in rows])
    hit = r == 1
    result = dict(count=len(rows), parsed=sum(x["parsed"] for x in rows),
                  detected=sum(x.get("detected", False) for x in rows),
                  changed=sum(x["changed"] for x in rows),
                  top1=hit.sum(0).tolist(), top3=((r > 0) & (r <= 3)).sum(0).tolist(),
                  recall=(r > 0).sum(0).tolist())
    delta = hit[:, -1].astype(int)-hit[:, 0]
    result.update(gain=int(sum(delta == 1)), loss=int(sum(delta == -1)),
                  recovered=int(sum((r[:, 0] == 0) & (r[:, -1] > 0))),
                  lost=int(sum((r[:, 0] > 0) & (r[:, -1] == 0))))
    return result


def costs(rows):
    result = {}
    for method in ("base", "global", "local", "rerank"):
        a = [r[method+"_ms"] for r in rows]
        result[method] = np.round(np.percentile(a, [50, 90]), 4).tolist()
        if method != "rerank":
            result[method+"_peak"] = max(r[method+"_peak"] for r in rows)
    return result


def negatives(rows):
    return dict(count=len(rows), returned=sum(r["n"] > 0 for r in rows),
                returned_wide=sum(r["m"] > 0 for r in rows), changed=sum(r["changed"] for r in rows))


def calculate(cases, records, info):
    assert len(cases) == len(records)
    for i, (c, r) in enumerate(zip(cases, records)):
        assert i == r["i"] and 0 <= r["n"] <= 8 and r["n"] <= r["m"] <= 16
        assert r["shown"] == r["n"]
        assert ("foil" in c) == ("pair" in r) and len(r["ranks"]) == len(METHODS)
        for m, pos in zip(METHODS, r["ranks"]):
            assert 0 <= pos <= (r["m"] if m == "wide" else r["n"])
        if not c["target"]:
            assert not any(r["ranks"])
        if not r["parsed"] or not r["n"]:
            assert not r["changed"]
        for m in ("base", "global", "local"):
            assert 0 < r[m+"_ms"] < 1e6 and 0 < r[m+"_peak"] < 1e6
        base, wide, whole, inside, local = r["ranks"]
        assert base == (wide if wide <= r["n"] else 0)
        assert bool(inside) == bool(base)
        assert not (whole or local) or wide
        assert (base == local or r["changed"])
    absent = records[128:]
    # The manifest interleaves 24 clear and eight vague cases per topic.
    clear = [r for c, r in zip(cases, records) if c["group"] == "clear"]
    vague = [r for c, r in zip(cases, records) if c["group"] == "vague"]
    assert len(clear) == 96 and len(vague) == 32
    by_topic = {}
    for topic in TOPICS:
        by_topic[topic] = group([r for c, r in zip(cases, records)
                                if c.get("topic") == topic and c["group"] == "clear"])
    result = group(clear)
    diff = [int(x["ranks"][-1] == 1) - int(x["ranks"][0] == 1) for x in clear]
    result["ci95_pp"] = bootstrap(diff)
    pairs = np.array([x["pair"] for x in clear if "pair" in x])
    pair = dict(count=len(pairs), wins=(pairs > 0).sum(0).tolist(), ties=(pairs == 0).sum(0).tolist())
    delay = costs(records)
    gate = dict(net=result["gain"]-result["loss"] >= 4, lower=result["ci95_pp"][0] > 0,
                vs_whole=result["top1"][-1] > result["top1"][2],
                top3=result["top3"][-1] >= result["top3"][0],
                recall=result["recall"][-1] >= result["recall"][0],
                fp_equal_by_design=all(r["shown"] == r["n"] for r in absent), vague=not any(x["changed"] for x in vague),
                p90=delay["local"][1] - delay["global"][1] <= 150)
    return dict(methods=list(METHODS), clear=result, vague=group(vague), by_topic=by_topic,
                pair=pair, near=negatives(absent[:12]), far=negatives(absent[12:]),
                latency=delay, clear_latency=costs(clear), index=info,
                criteria=gate, eligible=all(gate.values()))


def evaluate(public=False):
    _, cases = manifest()
    path = MANIFEST.parent/"region-results.jsonl" if public else ROOT/"results.jsonl"
    meta = MANIFEST.parent/"region-cost.json" if public else ROOT/"cost.json"
    info = json.loads(meta.read_bytes())
    assert info["sig"] == signature()
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    return calculate(cases, records, info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", action="store_true", help="Use the committed evidence")
    args = ap.parse_args()
    report = evaluate(args.public)
    print(json.dumps(report, indent=2))
    if not args.public:
        (ROOT/"summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
