"""Recompute paired outcomes from public numeric logs on CPU, without media."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from . import library_ask as ask
from .library_ask_data import PUBLIC
from .library_ask_eval import manifest
from .library_expand_check import time_stats
from .library_match import decide
from .library_memory import describe
from .library_rerank import eligible as no_reorder

AXES = {a.key:i for i,a in enumerate(ask.AXES)}


def ranked(row, c, checked):
    ids = row["ids"]
    n = len(ids)
    assert n == len(set(ids)) == len(row["sims"]) <= 8
    assert all(0 <= j < 383 for j in ids) and len(row["scores"]) == min(n, 4)
    assert sorted(row["sims"], reverse=True) == row["sims"]
    assert row["peak"] > 0 and all(0 <= row[k] < 1e6 for k in ("search_ms","ask_ms","verify_ms","checked_ms"))
    items = [dict(kind="album", id=i, similarity=s) for i,s in zip(ids, row["sims"])]
    clue = describe(c["q"])
    if checked:
        if n:
            ordered, weak = decide(items, row["scores"])
            assert weak == row["weak"]
            if not no_reorder(items, clue.main):
                items = ordered
            if weak:
                items = []
        else:
            assert not row["weak"]
    opts = row["checked" if checked else "fast"]
    if opts:
        assert ask.eligible(items, clue.full)
        assert len({key for key,v in opts}) == len(opts)
        for key,v in opts:
            assert not re.search(ask.AXES[AXES[key]].mentioned, clue.full)
            assert len(v) == n and set(v) <= {-1,0,1} and v[0] and -v[0] in v[:4]
            for side in (1,-1):
                assert sorted(ask.order(v,side)) == list(range(n))
    return [r["id"] for r in items], opts


def outcome(rank, option, answers, reverse=False):
    if not rank or not option:
        return rank
    axis, v = option
    side = {"+":1, "-":-1, "?":0}[answers[AXES[axis]]]
    return ask.order(v, -side if reverse else side).index(rank-1)+1


def ci(delta):
    rng = np.random.default_rng(31723)
    rows = np.asarray(delta).reshape(8, -1)
    values = sum(rng.choice(a, (10000,len(a))).sum(1) for a in rows)
    return np.percentile(100*values/rows.size, [2.5,97.5]).round(3).tolist()


def stats(rows, checked):
    _, cases, names = manifest()
    assert [r["i"] for r in rows] == list(range(len(cases)))
    results, axes, ask_ms, base_ms = [], Counter(), [], []
    neg = near = neg_asked = answered = skips = asked = outside = 0
    gains, losses, errors = [], [], []
    for c, row in zip(cases, rows):
        i = row["i"]
        ids, opts = ranked(row, c, checked)
        ask_ms.append(row["checked_ms" if checked else "ask_ms"])
        base_ms.append(row["search_ms"]+(row["verify_ms"] if checked else 0))
        if not c["target"]:
            neg += bool(ids)
            near += bool(ids) and i%16 != 15
            neg_asked += bool(opts)
            continue
        target = names.index(c["target"])
        rank = ids.index(target)+1 if target in ids else 0
        answers = c["answers"]
        first = opts[0] if opts else None
        fixed = next((op for op in opts if op[0] == "people"), None)
        if first:
            key, v = first
            axes[key] += 1
            asked += 1
            ans = answers[AXES[key]]
            skips += ans == "?"
            answered += ans != "?"
            outside += not rank
            if rank and ans != "?" and v[rank-1] == (1 if ans == "-" else -1):
                errors.append(i)
        moved = outcome(rank, first, answers)
        if moved == 1 and rank != 1:
            gains.append(i)
        if rank == 1 and moved != 1:
            losses.append(i)
        def hit(r):
            return np.array([r == 1, 0 < r <= 3, bool(r)], dtype=float)
        skip = hit(rank)
        correct = hit(moved)
        wrong = hit(outcome(rank, first, answers, True))
        random = np.mean([hit(outcome(rank, op, answers)) for op in opts], axis=0) if opts else skip
        res = dict(baseline=skip, people=hit(outcome(rank, fixed, answers)), uniform=random,
                   adaptive=correct, reverse=wrong, mixed=.5*skip+.4*correct+.1*wrong)
        assert all(np.isclose(v[2],skip[2]) for v in res.values())
        results.append(res)
    mat = {k:np.stack([r[k] for r in results]) for k in results[0]}
    delta = mat["adaptive"]-mat["baseline"]
    assert len(results) == 96 and len(gains)-len(losses) == delta[:,0].sum()
    main = ci(delta[:,0])
    groups = {k:a[:,0].reshape(8,2,6).sum((0,2)).tolist() for k,a in mat.items()
              if k in ("baseline","adaptive")}
    overhead = time_stats(ask_ms)
    return dict(counts={k:a.sum(0).round(3).tolist() for k,a in mat.items()}, groups=groups,
                top1_ci_pp=main, top3_ci_pp=ci(delta[:,1]),
                vs_uniform_ci_pp=ci((mat["adaptive"]-mat["uniform"])[:,0]),
                gains=gains, losses=losses, opposing=errors, asked=asked, answered=answered,
                unknown=skips, asked_without_target=outside, axes=axes, fp=neg, near=near,
                negative_asked=neg_asked, baseline_ms=time_stats(base_ms), extra_ms=overhead,
                total_ms=time_stats(np.add(base_ms,ask_ms)), peak=max(r["peak"] for r in rows),
                automatic=bool(not checked and delta[:,0].sum() >= 4 and delta[:,1].sum() >= 0
                               and main[0] > 0 and overhead["p90"] <= 120))


def report(rows):
    return dict(fast=stats(rows, False), checked=stats(rows, True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, nargs="?", default=PUBLIC/"ask-results.jsonl")
    print(json.dumps(report([json.loads(line) for line in p.parse_args().results.read_bytes().splitlines()])))
