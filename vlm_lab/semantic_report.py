"""Write a self-contained, media-free browser for the two separate studies."""
import json
from pathlib import Path

from .semantic_data import PUBLIC
from .semantic_results import records, prediction
from .state_data import PUBLIC as STATE

DEST = Path("runs/25 复杂视频问答与跨帧证据融合.html")
LABEL = dict(action_sequence="动作先后",action_prediction="下一步预测",
             unexpected_action="意外动作",scene_transition="场景切换",state="状态变化")


def title(r,k):
    idx = r["choice"] if k=="final" else prediction(r,k)
    return "ABCD"[idx]


def payload():
    data = []
    for name,rows,methods in (
        ("R24",records(),["four","full","single8","mean8","best","fused","reverse","fused_drop"]),
        ("R25",[json.loads(line) for line in (STATE/"scores.jsonl").read_bytes().splitlines()],
         ["four","full","plain_average","plain_peak","r24","balanced","final"])):
        for r in rows:
            row = dict(stage=name,task=LABEL[r.get("task","state")],idx=r["idx"],
                       sha=r["sha"][:12],gold="ABCD"[r["answer"]],
                       predictions={k:title(r,k) for k in methods},times=r["times"],
                       anchors=r["anchors"],cut=r.get("cut"),enabled=r.get("semantic"))
            data.append(row)
    return data


def main():
    src = Path(__file__).with_name("semantic_report.html").read_text("utf8")
    data = payload()
    if len(data)!=742:
        raise ValueError("Missing rows")
    DEST.parent.mkdir(exist_ok=True,parents=True)
    state = json.loads((STATE/"summary.json").read_bytes())
    sensitivity = state["sensitivity"]
    correct = state["overall"]["correct"]
    note = (f'R25 另测 200 段，R24 加权答对 {correct["r24"]} 题，校准与核对答对 {correct["final"]} 题。'
            f'实际倒排 {sensitivity["n"]} 题，四帧初答有 {sensitivity["base_changed"]} 题改变，'
            f'校准与核对有 {sensitivity["final_changed"]} 题改变。状态变化题多次复用相似问法。')
    DEST.write_text(src.replace("/*ROWS*/[]",json.dumps(data,ensure_ascii=False))
                    .replace("__STATE_NOTE__",note),"utf8")
    print(DEST,len(data))


if __name__=="__main__":
    main()
