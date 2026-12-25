import json
from pathlib import Path
from vlm_lab.paired_media import report


def test_archive_integrity():
    root = Path("examples/paired-media")
    rows = json.loads((root/"records.json").read_text(encoding="utf8"))
    assert len(rows) == 48
    assert report(rows) == json.loads((root/"summary.json").read_text())
    for left, right in zip(rows[::2], rows[1::2]):
        assert left["source"] == right["source"]
        assert (left["index"], right["index"]) == (0, 1)
        if left["media"] == "video":
            assert right["member"] == left["member"] + "_reverse"
    for r in rows:
        assert r["full_replay_checked"]
        total = 64*len(r["timestamp"])
        assert total == (512 if r["media"] == "video" else 64)
        scores = r["score"]
        methods = r["results"]
        assert methods["pair"]["kept"] == methods["joint"]["kept"]
        assert methods["merge"]["kept"] == methods["single"]["kept"]
        for name, result in methods.items():
            kept = set(result["kept"])
            assert len(kept) == len(result["kept"]) == (total if name == "full" else r["k"])
            assert {v//64 for v in kept} == set(range(total//64))
            start = set(methods["single"]["kept"])
            if name in ("joint", "pair", "unguarded"):
                for a, b, c in result["swaps"]:
                    assert a in start and b not in start and c in start
                    assert a in kept and b in kept and c not in kept
                    assert abs(r["response"][a]-r["response"][b]) >= .84999
                if name != "unguarded":
                    assert sum(scores[i] for i in kept) >= .99*sum(scores[i] for i in start)-1e-8
            assert len(result["links"]) == len({x[0] for x in result["links"]})
            for src, dest, similarity in result["links"]:
                assert src not in kept and dest in kept
                assert abs(r["response"][src]-r["response"][dest]) <= .30001
                assert similarity >= .59999
