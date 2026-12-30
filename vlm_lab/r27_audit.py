"""Inspect local source IDs, labels and input digests without loading model weights."""
from hashlib import sha256
import argparse
import numpy as np
from .r27_data import ROOT,OUT,key,old,video_inputs,dump,N_VIDEO,N_IMAGE
from .r27_results import hist,check,load
from .temporal_data import fingerprint


def audit(check_answers=False):
    hashes,pics=hist()
    policy=load(OUT/"freeze.json")
    fit=load(OUT/"fit.json")
    check(len(fit["history"])==320,"Missing history")
    old_stems=set()
    for i,((phase,t,idx,source,p,r),info) in enumerate(zip(old(),fit["history"],strict=True)):
        old_stems.add(r["question"].lower().strip())
        with np.load(OUT/"cache"/f"{i}.npz",allow_pickle=False) as sample:
            check(source==info["source"]==str(sample["src"]) and phase==info["phase"],"Historical split")
            check(int(sample["label"])==r["candidates"].index(r["answer"]),"Fit label")
            check(str(sample["sha"])==info["sha"] and info["sha"] in hashes,"Fit source")
    images=load(ROOT/"image/queries.json")
    check(fingerprint(ROOT/"image/queries.json")==policy["images"],"Changed image file list")
    check(len(images)==N_IMAGE,"Image count")
    for i,r in enumerate(images):
        check(r["image"] not in pics and r["sha256"] not in pics.values(),"Seen image")
        check(sha256((ROOT/"image"/(r["image"]+".jpg")).read_bytes()).hexdigest()==r["sha256"],"Image data")
        if check_answers:
            s=load(OUT/"images"/f"{i}.json")
            check(s["sha"]==r["sha256"] and s["source"]==key(r["image"]),"Image output")
            check([a["qid"] for a in s["answers"]]==[int(a["qid"]) for a in r["items"]],"Image questions")
    check(fingerprint(ROOT/"questions.json")==policy["questions"],"Changed video manifest")
    items=load(ROOT/"questions.json")
    check(items==video_inputs(),"Video inputs do not match original selection")
    check(len(items)==N_VIDEO,"Video count")
    labels=0
    signatures=set()
    seen_questions=set()
    for i,r in enumerate(items):
        check(key(r["name"])==policy["sources"][i],"Source order")
        f=ROOT/"video"/r["name"]
        sha=sha256(f.with_suffix(".mp4").read_bytes()).hexdigest()
        check(sha not in hashes,"Old clip or duplicate")
        hashes.add(sha)
        with np.load(f.with_suffix(".npz"),allow_pickle=False) as data:
            signature=sha256(data["frames"].tobytes()).hexdigest()
            check(len(data["frames"])==8 and sha==str(data["sha"]) and signature not in signatures,"Frame cache")
            signatures.add(signature)
        labels+=len(r["questions"])
        seen_questions.update(q["question"].lower().strip() for q in r["questions"])
        if check_answers:
            result=load(OUT/"eval"/f"{i}.json")
            check(result["source"]==key(r["name"]) and result["sha"]==sha and
                  result["frames"]==signature,"Output mismatch")
            for q,a in zip(r["questions"],result["answers"],strict=True):
                check(a["qid"]==q["id"] and a["label"]==q["answer_id"],"Archived label mismatch")
    return dict(historical_video_files=len(hashes)-len(items),prior_images=len(pics),
                historical_labels=len(fit["history"]),image_sources=len(images),
                video_sources=len(signatures),video_items=labels,distinct_video_stems=len(seen_questions),
                shared_video_stems=len(seen_questions & old_stems),answers_checked=check_answers)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--answers",action="store_true")
    result=audit(parser.parse_args().answers)
    dump(OUT/("audit.json" if result["answers_checked"] else "inputs.json"),result)
    print(result)
