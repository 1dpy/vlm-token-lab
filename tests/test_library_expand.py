"""Checks for the offline experiment. No access to weights or private indexes."""
import json

import pytest

from vlm_lab.library_expand_data import MANIFEST, PUBLIC
from vlm_lab import library_expand_eval as run
from vlm_lab.library_expand_check import paired, report


@pytest.mark.parametrize("scores,total,should", [
    ([],0,False), ([-2]*3,3,False), ([-2]*4,4,False),
    ([-2]*4,5,True), ([1.99,0,-1,-2],8,True), ([0,0,2,0],8,False),
])
def test_bounded_trigger(scores,total,should):
    assert run.extend(scores,total) is should


def test_tail_can_recover_target_or_displace_an_initial_match():
    rows=[dict(id=i,similarity=.115-i*.002,name=str(i)) for i in range(8)]
    first=[0,-1,-2,-3]
    both=first+[-2,4,-1,0]
    assert run.rank_record(rows,first,"5")["rank"]==6
    assert run.rank_record(rows,both,"5")["rank"]==1
    assert run.rank_record(rows,both,"0")["rank"]==2
    assert not run.rank_record([],[],"")["supported"]
    assert not run.rank_record(rows,first,"")["supported"]
    assert run.rank_record(rows,both,"")["supported"]
    assert run.rank_record(rows,both,"missing")["rank"]==0
    assert [x["id"] for x in rows]==list(range(8))


def test_resume_rejects_signature_change(tmp_path,monkeypatch):
    monkeypatch.setattr(run,"RESULTS",tmp_path)
    run.save(tmp_path/"000.json",{"i":0,"stamp":"abc"})
    assert list(run.existing([{}],"abc"))==[0]
    with pytest.raises(AssertionError):
        run.existing([{}],"def")


def test_paired_bootstrap_respects_sources():
    base=[False]*96
    fixed=[True]*12+[False]*84
    assert paired(base,fixed)["ci95_pp"]==[12.5,12.5]


def test_gallery_and_queries_are_disjoint():
    old=json.loads((PUBLIC/"rerank-queries.json").read_bytes())
    new=json.loads(MANIFEST.read_bytes())
    assert sum(r["size"] for r in new["gallery"].values())==628
    assert not {r["target"] for r in new["cases"]}&{r["name"] for g in old["cases"].values() for r in g}
    assert not {r["q"] for r in new["cases"]}&{r["query"] for g in old["cases"].values() for r in g}


def test_frozen_extension_results():
    rows=[json.loads(line) for line in (PUBLIC/"expand-results.jsonl").read_bytes().splitlines()]
    assert all("names" not in r and "stamp" not in r for r in rows)
    stats=report(rows)
    assert not stats["adopt"]
    assert [stats[m]["top1"]["hits"] for m in run.METHODS]==[73,74,74]
    assert [stats[m]["top3"]["hits"] for m in run.METHODS]==[77,80,80]
    assert [stats[m]["positive"]["second"] for m in run.METHODS]==[0,46,32]
    assert stats["adaptive"]["top1"]["ci95_pp"]==[0.,3.125]
    assert stats["triggered_tail_targets"]==stats["outside_four"]==5
    assert all(stats[m]["nonempty"]==23 and stats[m]["supported"]==1 for m in run.METHODS)
    assert sum(r["size"] for r in rows[96:])==126
    assert sum(r["four"]["rank"]==1 and bool(r["batches"]) and not r["four"]["supported"]
               for r in rows[:96])==2
