"""Replay the old ten queries and one category query on each GQA project test image."""
import argparse
import json
from pathlib import Path

from .grounding import Grounder, target
from .studio_io import decode_image
from .visual_help import grounding_request, parse_boxes

DATA = Path("data/gqa")
EX = Path("examples/chat")
RUNS = Path("runs")


def samples():
    pairs = json.loads((DATA/"pairs.json").read_bytes())
    test = json.loads((EX/"grounding-queries.json").read_bytes())
    dev = json.loads((EX/"chat-location.json").read_bytes())
    prompts = {r["qid"]: r["query"] for r in dev}
    prompts.update({qid: noun+"在哪里？" for qid, noun in test.items()})
    assert list(test) == [p["items"][0]["qid"] for p in pairs if p["split"] == "test"]
    rows = {}
    for image in pairs:
        for item in image["items"]:
            qid = item["qid"]
            if qid not in prompts:
                continue
            x, y, w, h = item["box"]
            rows[qid] = dict(qid=qid, image=image["image"], split=image["split"],
                             query=prompts[qid], reference=[x, y, x+w, y+h])
    assert len(rows) == 138 and len({rows[q]["image"] for q in test}) == 128
    return [rows[qid] for qid in prompts]


def load_image(key):
    return decode_image((DATA/(key+".jpg")).read_bytes())


def batch_boxes(run, pairs, loader=load_image):
    """Batched Qwen-only baseline. Left padding never changes a valid RoPE coordinate."""
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from transformers import DynamicCache
    args = []
    for image, query in pairs:
        visual = run.encode("image", [loader(image)])
        request = grounding_request("locate", query)
        args.append(run.prepare(visual, "image", [0.], request, [], "")[0])
    def pad(rows):
        return pad_sequence(rows, batch_first=True, padding_side="left")
    ids = pad([r[0][0] for r in args])
    mask = pad([torch.ones_like(r[0][0]) for r in args])
    # Duplicate the first input id in masked positions to avoid penalizing another token.
    ids[mask == 0] = args[0][0][0, 0]
    pos = pad([r[2][:, 0].T for r in args]).permute(2, 0, 1)
    embed = pad([r[1][0] for r in args])
    cache = DynamicCache(config=run.lm.config)
    kwargs = dict(inputs_embeds=embed, position_ids=pos)
    done = set()
    result = [None]*len(args)
    generated = []
    for step in range(90):
        state = run.lm(**kwargs, attention_mask=mask, use_cache=True, past_key_values=cache)
        logits = run.net.lm_head(state.last_hidden_state[:, -1]).float()
        tok = run.penalty(ids, logits).argmax(1, keepdim=True)
        generated.append(tok)
        if step % 5 == 4:
            texts = run.proc.tokenizer.batch_decode(torch.cat(generated, dim=1), skip_special_tokens=False)
            for j, text in enumerate(texts):
                if j in done:
                    continue
                clean = text.split("<|im_end|>")[0].split("<|endoftext|>")[0]
                parsed = parse_boxes(clean, args[j][-1].grid)
                if parsed:
                    result[j] = parsed[0]["box"]
                if parsed or clean != text:
                    done.add(j)
            if len(done) == len(args):
                break
        ids = torch.cat((ids, tok), dim=1)
        mask = torch.cat((mask, torch.ones_like(tok)), dim=1)
        kwargs = dict(input_ids=tok, position_ids=pos[:, :, -1:] + step + 1)
    return result


def replay(method, batch):
    import torch
    torch.set_num_threads(3)
    rows = samples()
    RUNS.mkdir(exist_ok=True)
    path = RUNS/f"grounding-{method}.jsonl"
    if method == "qwen":
        rows = [r for r in rows if r["split"] == "test"]
    else:
        batch = 1
    prev = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
    assert [r["qid"] for r in prev] == [r["qid"] for r in rows[:len(prev)]]
    if len(prev) == len(rows):
        return
    if method == "qwen":
        from .qwen_chat import QwenChat
        run = QwenChat()
    else:
        detector = Grounder()
    with torch.inference_mode(), path.open("a", encoding="utf8") as out:
        for start in range(len(prev), len(rows), batch):
            group = rows[start:start+batch]
            jobs = [(r["image"], r["query"]) for r in group]
            if method == "qwen":
                boxes = batch_boxes(run, jobs)
                records = [dict(qid=r["qid"], box=b) for r, b in zip(group, boxes, strict=True)]
            else:
                image, query = jobs[0]
                results = detector.locate(load_image(image), target(query))
                records = [dict(qid=group[0]["qid"], candidates=results)]
            for record in records:
                print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
            print(method, start+len(group), len(rows), flush=True)


def combine():
    old = {r["qid"]: r["box"] for r in json.loads((EX/"chat-location.json").read_bytes())}
    def read(name):
        return [json.loads(line) for line in (RUNS/f"grounding-{name}.jsonl").read_bytes().splitlines()]
    old.update({r["qid"]: r["box"] for r in read("qwen")})
    new = {r["qid"]: r["candidates"] for r in read("dino")}
    rows = samples()
    assert len(old) == len(new) == len(rows)
    # Post-hoc diagnostic only. Neither the count nor the reference reaches inference.
    questions = json.loads((DATA/"val_balanced_questions.json").read_bytes())
    refs = {r["qid"]: next(iter(questions[r["qid"]]["annotations"]["question"].values()))
            for r in rows}
    del questions
    graphs = json.loads((DATA/"val_sceneGraphs.json").read_bytes())
    for r in rows:
        qid = r["qid"]
        r.update(qwen=old[qid], candidates=new[qid])
        labels = graphs[r["image"]]["objects"]
        noun = labels[refs[qid]]["name"]
        r["same_category"] = sum(obj["name"] == noun for obj in labels.values())
    (RUNS/"grounding-study.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["qwen", "dino", "combine"])
    parser.add_argument("--batch", type=int, default=6)
    opts = parser.parse_args()
    if opts.method == "combine":
        combine()
    else:
        replay(opts.method, opts.batch)
