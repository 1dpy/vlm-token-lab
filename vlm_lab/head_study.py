"""Stage 2: calibrate heads on separate layouts, then freeze before generation."""
import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

from .paired import COLORS, SHAPES, local_top_two, predict, text_spans
from .probe import encode, generate
from .spatial import rank_positions, render, scenes

DEV_SEED, TEST_SEED, LAYERS, HEADS = 41027, 41028, 10, 9


def split():
    dev = list(scenes(DEV_SEED))[:24]
    test = list(scenes(TEST_SEED))
    def centers(items):
        return {tuple(map(tuple, s["centers"].values())) for s in items}
    if len(centers(dev + test + list(scenes()))) != 60:
        raise RuntimeError("Overlapping layouts")
    return dev, test


def head_maps(att, spans):
    """[layers, heads, prompt, patches] -> [layers, heads, patches]."""
    def norm(rows):
        x = att[:, :, rows].float().mean(2)
        return x / x.sum(-1, keepdim=True).clamp_min(1e-12)
    noun = spans["noun"]
    return norm(noun) - norm(slice(0, noun.start))


def region_masks(maps):
    """Top two within each block for all the candidate heads at once."""
    cells = torch.arange(64, device=maps.device).reshape(4, 2, 4, 2)
    blocks = cells.transpose(1, 2).reshape(16, 4)
    best = maps[..., blocks].argsort(dim=-1, descending=True, stable=True)[..., :2]
    ids = blocks.expand(*maps.shape[:-1], 16, 4).gather(-1, best).flatten(-2)
    return torch.zeros_like(maps).scatter_(-1, ids, 1)


def load_model(path, device):
    proc = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}
    model = Idefics3ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        attn_implementation="eager",
    ).to(device).eval()
    return model, proc


def extract(model, proc, image, noun):
    prompt, spans = text_spans(proc.tokenizer, noun)
    inputs, rows = encode(proc, image, prompt, model.device, model.dtype)
    ids = inputs["input_ids"][0]
    visual = ids == model.config.image_token_id
    out = model(**inputs, output_attentions=True, use_cache=False, return_dict=True)
    att = torch.stack([a[0, :, rows, :] for a in out.attentions[:LAYERS]])[..., visual]
    if att.shape[:2] != (LAYERS, HEADS) or att.shape[-1] != 64:
        raise ValueError("Unexpected attention grid")
    return inputs, out.image_hidden_states[0], att, spans, head_maps(att, spans)


def pick(scores):
    return scores.flatten().argsort(descending=True, stable=True)[:3].tolist()


def calibrate(model, proc, dev):
    values = []
    for n, spec in enumerate(dev, 1):
        image, counts = render(spec)
        for target, other in (SHAPES, SHAPES[::-1]):
            maps = extract(model, proc, image, target)[-1]
            def fraction(name):
                p = torch.tensor(counts[name], device=maps.device, dtype=torch.float64)
                return p / p.sum()
            advantage = fraction(target) - fraction(other)
            values.append((region_masks(maps) * advantage).sum(-1).cpu())
        print("Calibration", n, flush=True)
    scores = torch.stack(values).mean(0)
    return {"seed": DEV_SEED, "layouts": dev[::2], "criterion": "target_minus_other",
            "per_question": [v.tolist() for v in values], "scores": scores.tolist(),
            "head_ids_zero_based": pick(scores)}


def choose(att, spans, maps, selected):
    indices = torch.tensor(selected, device=att.device)
    # Preserve the multiplicity of each layer to isolate head selection.
    focused = maps.flatten(0, 1)[indices].mean(0)
    pooled = maps.mean(1)[indices // HEADS].mean(0)
    baseline, _ = rank_positions(att[2], spans)
    positions = {k: baseline[k] for k in ("even", "odd", "delta")}
    positions.update(pooled=local_top_two(pooled), focused=local_top_two(focused))
    return {k: v.tolist() for k, v in positions.items()}


def evaluate(model, proc, spec, selected):
    image, counts = render(spec)
    pair = []
    for shape in SHAPES:
        inputs, vectors, att, spans, maps = extract(model, proc, image, shape)
        masks = choose(att, spans, maps, selected)
        original = generate(model, proc.tokenizer, **inputs)
        pair.append((inputs["input_ids"][0], vectors, masks, original))
    answers = {}
    for i, (ids, vectors, masks, original) in enumerate(pair):
        methods = {}
        masks["swapped"] = pair[1-i][2]["focused"]
        for name, keep in masks.items():
            text = predict(model, proc.tokenizer, ids, vectors, keep)
            methods[name] = {"keep": keep, "answer": text}
        answers[SHAPES[i]] = {"original": original, "methods": methods}
    return {**spec, "cases": answers, "pixel_counts": counts}


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    + "\n", encoding="utf-8")


@torch.inference_mode()
def run(args):
    dev, test = split()
    model, proc = load_model(args.model, args.device)
    calibration = calibrate(model, proc, dev)
    path = args.output / "calibration.json"
    save(path, calibration)
    selected = json.loads(path.read_text(encoding="utf-8"))["head_ids_zero_based"]
    print("Selected:", selected, flush=True)
    results = {"model": "HuggingFaceTB/SmolVLM-256M-Instruct",
               "torch": str(torch.__version__), "transformers": transformers.__version__,
               "dtype": str(model.dtype), "colors": COLORS, "seed": TEST_SEED,
               "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
               "head_ids_zero_based": selected, "scenes": []}
    for i, spec in enumerate(test, 1):
        results["scenes"].append(evaluate(model, proc, spec, selected))
        print("Test", i, flush=True)
    save(args.output / "test.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/heads"))
    run(parser.parse_args())
