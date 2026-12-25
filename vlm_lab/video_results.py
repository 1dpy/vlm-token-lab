"""Verify paired video trials and export a portable, frame-free research archive."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import gzip
import json
from pathlib import Path

import numpy as np

from .evidence import Settings, contrast
from .results import load, pct
from .video_study import MODES, SPEED

COMPARISONS = (
    ("joint", "single"), ("dual", "dual_single"), ("dual", "joint"),
    ("dual", "full"), ("joint", "full"), ("dual", "frame"), ("dual", "single"),
    ("dual_single", "single"), ("joint", "pair"), ("joint", "merge"),
    ("dual", "dual_pair"), ("dual", "dual_merge"),
)


def require(cond, message):
    if not cond:
        raise ValueError(message)


def read(folder):
    packed = folder/"records.json.gz"
    if packed.exists():
        with gzip.open(packed, "rt", encoding="utf8") as fp:
            pairs = json.load(fp)
    else:
        pairs = [load(path) for path in sorted(folder.glob("source-*.json"))]
    return load(folder/"design.json"), pairs, load(folder/"timing.json")


def signals(row):
    q, b, qr, br = row["attention"]
    response, prob = contrast(q, b, 512)
    alt, other = contrast(qr, br, 512)
    return response, alt.reshape(8,64)[::-1].reshape(-1), prob, (prob + other.reshape(8,64)[::-1].reshape(-1))/2


def local(i, j):
    a, b = divmod(i, 64)
    c, d = divmod(j, 64)
    return i != j and max(abs(a-c), abs(b//8-d//8), abs(b%8-d%8)) <= 1


def check_scores(row, ref=None):
    choices, modes, k = row["choices"], row["modes"], row["k"]
    times = row["times"]
    require(row["verified"] and len(times) == 8 and times[0] == 0 and np.all(np.diff(times) > 0), "Frame order")
    require(choices in ("ABC", "ABCD") and set(modes) == set(MODES), "Choices or conditions")
    cfg = Settings()
    resp, alt, one, dual = signals(row)
    rank = np.argsort(-one, kind="stable")
    trial = 1 + np.searchsorted(np.cumsum(one[rank]), cfg.mass)
    require(k == int(np.clip(trial, 512//6, 1024//3)), "Incorrect adaptive budget")
    for name, r in modes.items():
        values = np.array([r["logits"], r["back"]])
        require(values.shape == (2, len(choices)) and np.isfinite(values).all(), "Invalid scores")
        for tag, z in (("", values[0]), ("delta_", values[0]-values[1])):
            pred = choices[int(z.argmax())]
            require(r[tag+"pred"] == pred and isinstance(r[tag+"correct"], bool), "Prediction mismatch")
            if ref is not None:
                require(r[tag+"correct"] == (pred == ref), "Answer mismatch")
        slots = r["kept"]
        if name == "full":
            require(not slots and not r["swaps"] and not r["links"], "Full replay has a mask")
            continue
        require(len(slots) == k and slots == sorted(set(slots)) and
                {t//64 for t in slots} == set(range(8)), "Invalid retention")
        use_dual = name.startswith("dual")
        score = dual if use_dual else one
        anchors = (np.argmax(score.reshape(8,64), 1) + 64*np.arange(8)).tolist()
        selected = set(slots)
        require(set(anchors) <= selected, "Missing frame anchor")
        total = np.argsort(-score, kind="stable")
        if name == "frame":
            base = {int(j) for i in range(8)
                    for j in total[total//64 == i][:k//8+int(i < k%8)]}
        else:
            base = set(anchors)
            for pos in total:
                if len(base) == k:
                    break
                base.add(int(pos))

        def gap(i, j):
            one_gap = abs(resp[i]-resp[j])
            return max(one_gap, abs(alt[i]-alt[j])) if use_dual else one_gap

        before = float(score[sorted(base)].sum())
        require(len(r["swaps"]) <= int(k*cfg.reserve), "Too many swaps")
        if name not in ("pair","joint","dual_pair","dual"):
            require(not r["swaps"], "Unexpected swaps")
        if name not in ("merge","joint","dual_merge","dual"):
            require(not r["links"], "Unexpected merging")
        protected = set()
        loss = 0.
        active = base.copy()
        for u, v, w in r["swaps"]:
            require(u in base and v not in base and w in base and u != w and
                    u in active and w in active and v not in active and w not in anchors and
                    {u, v, w}.isdisjoint(protected) and u in selected and v in selected and w not in selected,
                    "Illegal substitution")
            require(local(u,v) and gap(u,v) >= cfg.protect_gap-1e-9, "Invalid pair")
            active.remove(w)
            active.add(v)
            loss += max(0., score[w]-score[v])
            protected.update((u, v))
        require(active == selected and loss <= before*cfg.max_loss+1e-9, "Score bound or mask violated")
        sources = set()
        for u, v, sim in r["links"]:
            require(0 <= u < 512 and u not in selected and u not in sources and v in selected and
                    local(u,v) and gap(u,v) <= cfg.merge_gap+1e-9 and cfg.similarity-1e-6 <= sim <= 1.00001,
                    "Invalid merge")
            sources.add(u)
    for a, b in [("single", "merge"), ("pair", "joint"), ("dual_single", "dual_merge"), ("dual_pair", "dual")]:
        require(modes[a]["kept"] == modes[b]["kept"] and modes[a]["swaps"] == modes[b]["swaps"],
                "Different masks in matched ablations")


def verify(design, pairs, repeat, labels=None):
    sources = [p["source"] for p in pairs]
    dev = design["dev"]
    require(design["split"] in ("dev", "test") and len(set(dev)) == len(dev) == 12, "Unknown split")
    n = 72 if design["split"] == "test" else 12
    require(len(set(sources)) == len(sources) == n and design["sources"] == sources, "Missing or duplicate source")
    require(set(sources).isdisjoint(dev) if n == 72 else sources == dev, "Source leakage")
    require(design["policy"] == asdict(Settings()) and design["grid"] == [8, 8, 8] and
            design["modes"] == list(MODES) and design["speed"] == list(SPEED), "Wrong configuration")
    if labels is not None:
        require([x["source"] for x in labels] == sources, "Mismatched labels")
    for i, p in enumerate(pairs):
        require(len(p["rows"]) == 2 and p["rows"][0]["choices"] == p["rows"][1]["choices"], "Incomplete pair")
        if labels is not None:
            require(labels[i]["choices"] == p["rows"][0]["choices"] and p["dim"] == labels[i]["dim"],
                    "Choice set or category changed")
        for j, r in enumerate(p["rows"]):
            check_scores(r, labels[i]["labels"][j] if labels is not None else None)
    expected = {(x,i,t,m) for x in sources[:4] for i in (0,1) for t in range(3) for m in SPEED}
    require({(r["source"],r["index"],r["trial"],r["mode"]) for r in repeat} == expected and
            len(repeat) == len(expected), "Incorrect timing sample")
    for r in repeat:
        row = pairs[sources.index(r["source"])]["rows"][r["index"]]
        require(0 < r["ms"] < float("inf") and 0 < r["mib"] < float("inf") and
                r["k"] == (512 if r["mode"] == "full" else row["k"]), "Invalid timing")
        require(len(r["logits"]) == len(row["choices"]) and np.isfinite(r["logits"]).all() and
                r["pred"] == row["choices"][int(np.argmax(r["logits"]))], "Bad timing logits")


def paired(a, b, indices):
    delta = np.asarray(a, int) - np.asarray(b, int)
    means = delta.reshape(len(indices[0]), -1).mean(1)
    draws = means[indices].mean(1)*100
    return dict(gain=int((delta > 0).sum()), loss=int((delta < 0).sum()),
                pp=round(float(delta.mean())*100, 4), low=pct(draws, 2.5), high=pct(draws, 97.5))


def centered(r):
    z = np.subtract(r["logits"], r["back"])
    return z - z.mean()


def summarize(design, pairs, repeat, labels=None):
    verify(design, pairs, repeat, labels)
    rows = [r for p in pairs for r in p["rows"]]
    n = len(rows)
    mask = [r["k"] for r in rows]
    kinds = sorted({p["dim"] for p in pairs})
    methods = {}
    ok, both, shift = {}, {}, {}
    lookup = {(p["source"], j): r for p in pairs for j, r in enumerate(p["rows"])}
    for m in MODES:
        values = [r["modes"][m] for r in rows]
        ok[m] = hits = np.array([x["correct"] for x in values])
        both[m] = hits.reshape(-1, 2).all(1)
        shift[m] = np.array([x["delta_correct"] for x in values])
        diff = [centered(x)-centered(row["modes"]["full"]) for row,x in zip(rows, values)]
        st = dict(correct=int(hits.sum()), accuracy=round(100*float(hits.mean()), 4), both=int(both[m].sum()),
                  different=sum(a["pred"] != b["pred"] for a,b in zip(values[::2],values[1::2])),
                  delta_correct=int(shift[m].sum()), delta_both=int(shift[m].reshape(-1,2).all(1).sum()),
                  logit_rmse=round(float(np.sqrt(np.mean([np.mean(d*d) for d in diff]))), 6),
                  swaps=sum(len(x["swaps"]) for x in values), links=sum(len(x["links"]) for x in values),
                  temporal_swaps=sum(u//64 != v//64 for x in values for u,v,_ in x["swaps"]),
                  temporal_links=sum(u//64 != v//64 for x in values for u,v,_ in x["links"]),
                  by_kind={k: [sum(r["modes"][m]["correct"] for p in pairs if p["dim"]==k for r in p["rows"]),
                               sum(2 for p in pairs if p["dim"]==k)] for k in kinds})
        timed = [r for r in repeat if r["mode"] == m]
        if timed:
            st["time"] = dict(n=len(timed), median_ms=pct([x["ms"] for x in timed]),
                              p95_ms=pct([x["ms"] for x in timed], 95), peak_mib=max(x["mib"] for x in timed),
                              changed=sum(x["pred"] != lookup[x["source"], x["index"]]["modes"][m]["pred"]
                                          for x in timed))
        methods[m] = st
    indices = np.random.default_rng(1205).integers(len(pairs), size=(5000,len(pairs)))
    comps = {f"{a}-{b}": dict(answer=paired(ok[a],ok[b],indices), both=paired(both[a],both[b],indices),
                              delta=paired(shift[a],shift[b],indices)) for a,b in COMPARISONS}
    return dict(split=design["split"], sources=len(pairs), n=n, k=round(sum(mask)/n, 4),
                min_k=min(mask), max_k=max(mask), retained_pct=round(100*sum(mask)/(512*n), 4),
                answer_letters=dict(Counter(r["modes"]["full"]["pred"] for r in rows)),
                methods=methods, contrasts=comps)


def export(src, dest, verify_labels=False):
    design, pairs, repeat = read(src)
    labels = None
    if verify_labels:
        from .paired_media import video_split
        labels = video_split()[int(design["split"] == "test")]
    report = summarize(design, pairs, repeat, labels)
    dest.mkdir(parents=True, exist_ok=True)
    for key, data in (("summary", report), ("timing", repeat), ("design", design)):
        (dest/(key+".json")).write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    raw = json.dumps(pairs, separators=(",", ":")).encode()
    (dest/"records.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    with (dest/"scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source","reversed","kind","method","kept","prediction","correct","delta_prediction",
                    "delta_correct","swapped","merged"])
        for p in pairs:
            for j, row in enumerate(p["rows"]):
                for m, x in row["modes"].items():
                    w.writerow([p["source"],j,p["dim"],m,512 if m=="full" else row["k"],x["pred"],
                                int(x["correct"]),x["delta_pred"],int(x["delta_correct"]),
                                len(x["swaps"]),len(x["links"])])
    print("Verified", report["n"], "clips,", len(repeat), "timing observations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify-labels", action="store_true")
    args = parser.parse_args()
    export(args.src, args.dest, args.verify_labels)
