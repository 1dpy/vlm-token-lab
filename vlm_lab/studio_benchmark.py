"""Paired end-to-end HTTP timings for the local two-answer interface, development only."""
import argparse
import http.client
import json
from pathlib import Path
from statistics import median
from threading import Thread
import time
from urllib.parse import quote
from zipfile import ZipFile

from .get_video import DATA
from .paired_media import video_split
from .studio import Studio, server

WARM = "How many people appear?\nA. None\nB. One or more"
CHECKS = ("times","original","compressed","scores","kept","swaps","links")


def summarize(rows):
    cold = [median(x["cold_ms"]) for x in rows]
    warm = [median(x["warm_ms"]) for x in rows]
    return dict(clips=len(rows), rounds=len(rows[0]["cold_ms"]),
                identical=sum(all(x["identical"]) for x in rows),
                frames_reused=sum(all(x["frames_reused"]) for x in rows),
                faster=sum(b<a for a,b in zip(cold,warm)),
                cold_ms=round(median(cold),3), warm_ms=round(median(warm),3),
                paired_ratio=round(median(b/a for a,b in zip(cold,warm)),5))


def ask(host, port, token, data, q, use):
    headers = {"X-Lab":token, "X-Kind":"video", "X-Mode":"dual", "X-Reuse":str(int(use)),
               "Origin":f"http://{host}:{port}", "X-Question":quote(q,safe="")}
    started = time.perf_counter()
    conn = http.client.HTTPConnection(host,port,timeout=240)
    try:
        conn.request("POST","/predict",data,headers)
        res = conn.getresponse()
        out = json.loads(res.read())
        elapsed = (time.perf_counter()-started)*1000
        if res.status != 200:
            raise RuntimeError(out["error"])
        return out,round(elapsed,3)
    finally:
        conn.close()


def run(folder, rounds):
    if rounds < 1:
        raise ValueError("At least one paired round is required")
    folder.mkdir(parents=True,exist_ok=True)
    jobs = [(s["source"]+suffix,s["question"]) for s in video_split()[0]
            for suffix in ("","_reverse")]
    rows = []
    app = Studio()
    with server(0,app) as srv, ZipFile(DATA/"tempcompass_videos.zip") as archive:
        thread = Thread(target=srv.serve_forever,daemon=True)
        thread.start()
        try:
            for i,(member,question) in enumerate(jobs):
                raw = archive.read("videos/"+member+".mp4")

                def request(q,use):
                    return ask(*srv.server_address,app.token,raw,q,use)

                if not i:
                    request(WARM,False)  # Load and warm the model outside the recorded trials.
                row = dict(member=member,cold_ms=[],warm_ms=[],identical=[],frames_reused=[],
                           cold_decode_ms=[],warm_decode_ms=[])
                for trial in range(rounds):
                    answers={}
                    for use in ((False,True) if (i+trial)%2==0 else (True,False)):
                        if use:
                            request(WARM,True)
                        result,ms=request(question,use)
                        if result["loaded"] or result["cache_hit"]!=use:
                            raise RuntimeError("Unexpected cache or model state")
                        answers[use]=result
                        key = "warm" if use else "cold"
                        row[key+"_ms"].append(ms)
                        row[key+"_decode_ms"].append(result["decode_ms"])
                    row["identical"].append(all(answers[True][k]==answers[False][k] for k in CHECKS))
                    row["frames_reused"].append(answers[True]["decode_hit"])
                rows.append(row)
                print(member, summarize(rows),flush=True)
                (folder/"records.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
        finally:
            srv.shutdown()
            thread.join(timeout=2)
    (folder/"summary.json").write_text(json.dumps(summarize(rows),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/studio-benchmark"))
    parser.add_argument("--rounds",type=int,default=3)
    args=parser.parse_args()
    run(args.out,args.rounds)
