"""Self-contained R26 review. No video frames, questions or answer text in the report."""
from pathlib import Path
import json
import numpy as np
from .change_data import PUBLIC,GROUPS
from .change_results import records,METHODS
from .change_gate import decide

DEST = Path("runs/26 状态判断与误改复核.html")


def payload():
    result = []
    for row in records():
        for item in row["answers"]:
            d = decide(item["rule"],item["scores"]["four"],item["evidence"])
            signal = item["evidence"] if item["rule"]["path"] in ("light","device") else None
            result.append(dict(group=GROUPS.index(row["group"]),idx=row["index"],qid=item["qid"],
                      key=row["sha"][:12],answer=item["label"],reason=d["reason"],
                      values=[int(np.argmax(item["scores"][k])) for k in METHODS],
                      curve=signal["curve"] if signal else None,activation=d.get("activation"),
                      times=row["times"],anchors=row["anchors"]))
    return result


def main():
    data = payload()
    if len(data)!=379:
        raise ValueError("Incomplete study")
    summary = json.loads((PUBLIC/"summary.json").read_bytes())
    report = Path(__file__).with_name("change_report.html").read_text("utf8")
    report = report.replace("/*DATA*/null",json.dumps(dict(rows=data,stats=summary),
                     ensure_ascii=False,allow_nan=False,separators=(",",":")))
    DEST.parent.mkdir(exist_ok=True,parents=True)
    DEST.write_text(report,"utf8")
    print(DEST)


if __name__=="__main__":
    main()
