"""One pass over the locked album. Save independent checkpoints outside Git."""
from hashlib import sha256
import json
from pathlib import Path
import time

from . import library_ask as ask
from .library import query_text
from .library_abstain_eval import timed
from .library_ask_data import ALBUM, MANIFEST, ROOT, TOPICS, attach
from .library_expand_eval import save
from .library_match import verify
from .library_memory import describe
from .library_rerank import check_photos, qwen_engine

CASES = ROOT/"measured"


def signature():
    h = sha256(MANIFEST.read_text(encoding="utf8").encode())
    for name in ("library_ask", "library_ask_eval", "library_ask_data", "library_http",
                 "library_memory", "library_rerank", "library_match", "library_photos"):
        h.update(Path(__file__).with_name(name+".py").read_text(encoding="utf8").encode())
    return h.hexdigest()


def manifest():
    data = json.loads(MANIFEST.read_bytes())
    groups, cases = data["gallery"], data["cases"]
    assert list(groups) == list(TOPICS)
    names = [n for g in groups.values() for n in g["ids"]]
    assert len(names) == len(set(names)) == 383 and all(n.isdigit() for n in names)
    assert len(cases) == len({query_text(c["q"]) for c in cases}) == 128
    for i, c in enumerate(cases):
        t, j = TOPICS[i//16], i%16
        assert c["topic"] == t and c["target"] == (groups[t]["ids"][j] if j < 12 else "")
        assert len(c["answers"]) == (9 if j < 12 else 0) and set(c["answers"]) <= set("+-?")
    return groups, cases, names


def measure(lib, text, names):
    import torch
    lib.queries.clear()
    lib.reranker.memo.clear()
    torch.cuda.reset_peak_memory_stats()
    data, search_ms = timed(lambda:lib.search(text, "album", "", 0, recall=True))
    rows = data["items"]
    assert len(rows) == data["total"] <= 8
    clue = describe(text)
    assert data["needle"] == clue.main
    first, ask_ms = timed(lambda:ask.suggest(lib, rows, clue.full))
    (ordered, meta), verify_ms = timed(lambda:verify(lib, rows, clue.main))
    assert not rows or (not meta["reason"] and meta["used"] == min(4, len(rows)) and not meta["cache"])
    checked, checked_ms = timed(lambda:ask.suggest(lib, ordered, clue.full, meta["weak"]))
    assert sorted(r["id"] for r in rows) == sorted(r["id"] for r in ordered)
    scores = next(reversed(lib.reranker.memo.values())) if rows else []
    # Preserve every viable split for the uniform-question control, outside the timed path.
    def options(items, weak, shown):
        opts = (ask.choose(lib.index, items, clue.full, lib.ask_probes)
                if ask.eligible(items, clue.full, weak) else [])
        assert ask.cards(opts) == shown
        return [[a.key, v] for _, a, v in opts]
    return dict(ids=[names.index(r["name"][:-4]) for r in rows],
                sims=[r["similarity"] for r in rows], scores=scores, weak=meta["weak"],
                fast=options(rows, False, first), checked=options(ordered, meta["weak"], checked),
                search_ms=search_ms, verify_ms=verify_ms, ask_ms=ask_ms, checked_ms=checked_ms,
                peak=round(torch.cuda.max_memory_allocated()/2**20, 1))


def main():
    groups, cases, names = manifest()
    assert json.loads((ROOT/"gallery.json").read_bytes()) == groups
    for g in groups.values():
        items = [(n, sha256((ALBUM/(n+".jpg")).read_bytes()).hexdigest()) for n in g["ids"]]
        assert sha256(json.dumps(items).encode()).hexdigest() == g["fingerprint"]
    sig = signature()
    CASES.mkdir(exist_ok=True)
    records = {}
    for p in CASES.glob("*.json"):
        row = json.loads(p.read_bytes())
        i = row["i"]
        assert row.pop("sig") == sig and 0 <= i < len(cases) and p.name == f"{i:03}.json"
        records[i] = row
    if len(records) < len(cases):
        from .studio import Studio
        from PIL import Image
        import torch
        lib = Studio().library
        attach(lib, groups)
        start = time.perf_counter()
        lib.encoder()
        chat, reason = qwen_engine(lib.app)
        if reason:
            raise RuntimeError(reason)
        check_photos(chat, [Image.new("RGB", (336,336),"gray")]*4, "一张灰色的画面")
        torch.cuda.synchronize()
        warm = round(time.perf_counter()-start, 3)
        _, prompt_ms = timed(lambda:ask.prompts(lib))
        print("warmup_s", warm, "first_prompts_ms", prompt_ms, "resume", len(records), flush=True)
        for i, c in enumerate(cases):
            if i in records:
                continue
            rec = dict(i=i, **measure(lib, c["q"], names))
            save(CASES/f"{i:03}.json", dict(sig=sig, **rec))
            records[i] = rec
            if len(records)%8 == 0:
                print("saved",len(records), flush=True)
    (ROOT/"results.jsonl").write_bytes(b"".join((json.dumps(records[i])+"\n").encode()
                                                for i in range(len(cases))))


if __name__ == "__main__":
    main()
