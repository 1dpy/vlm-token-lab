"""Held-out original TempCompass clips. See docs/17-protocol.md."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache

from .qwen_chat import QwenChat
from .studio_io import SAMPLES, decode_video

OUT = Path("runs/frame-study.jsonl")
MODES = ("fixed8", "adaptive", "matched")


def cases():
    old = json.loads(Path("examples/chat/chat-answers.json").read_bytes())
    exclude = {n for row in old for n in re.findall(r"\d+", row["video"])}
    rows = pq.read_table("data/tempcompass/test-00000-of-00001.parquet").to_pylist()
    groups = {}
    for i, row in enumerate(rows):
        name = row["video_id"]
        if name.isdecimal() and name not in exclude:
            groups.setdefault(name, []).append((i, row))
    assert len(groups) == 182 and sum(map(len, groups.values())) == 818
    return groups


def variants(data):
    frames, times, meta = decode_video(data, adaptive=True)
    result = {"adaptive": (frames, times)}
    for name, k in (("fixed8", 8), ("matched", len(times))):
        if name == "matched" and k == 8:
            result[name] = result["fixed8"]
            continue
        seq, ts = decode_video(data, uniform_count=k)
        for frame in seq:
            frame.thumbnail((1024, 1024))
        result[name] = seq, ts
    return meta, result


def predict(run, frames, times, rows):
    visual = run.encode("video", frames)
    size = len(visual.values)
    parts = []
    for _, row in rows:
        question = row["question"] + "\n请根据视频只回答正确选项的英文字母。"
        args, _ = run.prepare(visual, "video", times, question, [], "")
        parts.append(args)
    # Only the common prompt up to and including the video is cached.
    ids, embeds, pos, first = parts[0][:4]
    cut = first + size
    for seq, _, p, start, span, _ in parts:
        assert start == first and cut <= span.start
        assert torch.equal(seq[:, :cut], ids[:, :cut]) and torch.equal(p[:, :, :cut], pos[:, :, :cut])
    cache = DynamicCache(config=run.lm.config)
    run.lm(inputs_embeds=embeds[:, :cut], position_ids=pos[:, :, :cut],
           use_cache=True, past_key_values=cache)
    cache.batch_repeat_interleave(len(parts))
    # Right padding is strictly after the scored position under causal attention.
    inputs = pad_sequence([x[1][0, cut:] for x in parts], batch_first=True)
    positions = pad_sequence([x[2][:, 0, cut:].T for x in parts], batch_first=True).permute(2, 0, 1)
    last = [x[0].shape[1] - cut - 1 for x in parts]
    hidden = run.lm(inputs_embeds=inputs, position_ids=positions, use_cache=True,
                    past_key_values=cache).last_hidden_state
    logits = run.net.lm_head(hidden[range(len(parts)), last]).float()
    answers = []
    for j, args in enumerate(parts):
        token = run.penalty(args[0], logits[j:j+1]).argmax(-1).item()
        text = run.proc.tokenizer.decode([token]).strip()
        answers.append(text if text in ("A", "B", "C", "D") else None)
    return size, answers


@torch.inference_mode()
def main():
    groups = cases()
    OUT.parent.mkdir(exist_ok=True)
    done = [json.loads(line)["video"] for line in OUT.read_bytes().splitlines()] if OUT.exists() else []
    assert done == list(groups)[:len(done)]
    todo = list(groups)[len(done):]
    if not todo:
        return
    torch.set_num_threads(3)
    run = QwenChat()
    with ZipFile(SAMPLES["video"][0]) as z, ThreadPoolExecutor(1) as pool, OUT.open("a", encoding="utf8") as out:
        def load(name):
            return variants(z.read("videos/" + name + ".mp4"))
        future = pool.submit(load, todo[0])
        for i, name in enumerate(todo):
            meta, batch = future.result()
            if i + 1 < len(todo):
                future = pool.submit(load, todo[i+1])
            rows = groups[name]
            records = [dict(row=j, dim=x["dim"], correct=x["answer"][0]) for j, x in rows]
            tokens = {}
            for mode in MODES:
                if mode == "matched" and batch[mode] is batch["fixed8"]:
                    tokens[mode] = tokens["fixed8"]
                    for r in records:
                        r[mode] = r["fixed8"]
                    continue
                tokens[mode], predictions = predict(run, *batch[mode], rows)
                for r, pred in zip(records, predictions, strict=True):
                    r[mode] = pred
            assert tokens["adaptive"] == tokens["matched"]
            info = dict(video=name, indices=meta["indices"], total=meta["total"], tokens=tokens, rows=records)
            print(json.dumps(info), file=out, flush=True)
            print(len(done)+i+1, name, len(rows), len(meta["indices"]), flush=True)


if __name__ == "__main__":
    main()
