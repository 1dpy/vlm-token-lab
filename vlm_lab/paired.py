"""Controlled prompt ablation on a balanced set of synthetic shape pairs."""
import argparse
import json
import platform
from itertools import permutations
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageDraw, __version__ as pillow_version
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

from .compression import select, shorten
from .probe import encode, generate

COLORS = {"red": "#ff0000", "blue": "#0000ff", "green": "#008000", "yellow": "#ffff00"}
CENTERS = {"left": (128, 256), "right": (384, 256), "top": (256, 128), "bottom": (256, 384)}
SHAPES = ("square", "circle")
METHODS = ("full", "body", "noun", "checker", "local")
LAYER = 2  # zero-based
K = 32


def scenes():
    for square, circle in permutations(COLORS, 2):
        for side in CENTERS:
            yield {"id": f"{square}-{circle}-{side}", "square": square,
                   "circle": circle, "square_side": side}


def render_scene(spec):
    """Pixel counts are used by the evaluator only, never by the selectors."""
    image = Image.new("RGB", (512, 512), "white")
    counts = {}
    x, y = CENTERS[spec["square_side"]]
    for label, (cx, cy) in zip(SHAPES, [(x, y), (512-x, 512-y)]):
        mask = Image.new("L", image.size, 0)
        pen = ImageDraw.Draw(mask)
        draw = pen.rectangle if label == "square" else pen.ellipse
        draw((cx-80, cy-80, cx+79, cy+79), fill=255)
        image.paste(COLORS[spec[label]], (0, 0, 512, 512), mask)
        counts[label] = [
            mask.crop((i, j, i+64, j+64)).histogram()[255]
            for j in range(0, 512, 64) for i in range(0, 512, 64)
        ]
    return image, counts


def text_spans(tokenizer, noun):
    prefix = "What color is the"
    body = f"{prefix} {noun}?"
    prompt = body + " Answer with one word."
    tokens = lambda s: tokenizer.encode(s, add_special_tokens=False)
    ids = tokens(prompt)
    for part in (prefix, f"{prefix} {noun}", body):
        if tokens(part) != ids[:len(tokens(part))]:
            raise ValueError("Template boundary falls inside a token")
    return prompt, {
        "full": slice(0, len(ids)), "body": slice(0, len(tokens(body))),
        "noun": slice(len(tokens(prefix)), len(tokens(f"{prefix} {noun}"))),
    }


def local_top_two(score):
    """Take two patches per 2x2 neighborhood, then restore raster order."""
    cells = torch.arange(64, device=score.device).reshape(4, 2, 4, 2)
    blocks = cells.permute(0, 2, 1, 3).reshape(16, 4)
    ranking = score[blocks].argsort(dim=1, descending=True, stable=True)
    return blocks.gather(1, ranking[:, :2]).flatten().sort().values


def choose(attention, spans):
    # attention is [heads, tokens of the user message, 64 visual positions].
    if attention.ndim != 3 or attention.shape[-1] != 64:
        raise ValueError("Expected one 8 by 8 grid")
    scores = {key: attention[:, part, :].float().mean((0, 1)) for key, part in spans.items()}
    positions = {key: select(score, count=K) for key, score in scores.items()}
    ids = torch.arange(64, device=attention.device)
    positions["checker"] = ids[(ids // 8 + ids % 8) % 2 == 0]
    positions["local"] = local_top_two(scores["noun"])
    return {name: pos.tolist() for name, pos in positions.items()}


def collect(model, processor, image, noun):
    question, spans = text_spans(processor.tokenizer, noun)
    inputs, rows = encode(processor, image, question, model.device, model.dtype)
    ids = inputs["input_ids"][0]
    visual = ids == model.config.image_token_id
    out = model(**inputs, output_attentions=True, use_cache=False, return_dict=True)
    vectors = out.image_hidden_states[0]
    if vectors.shape[0] != 64 or visual.sum() != 64:
        raise ValueError("Expected 64 image tokens")
    positions = choose(out.attentions[LAYER][0, :, rows, :][:, :, visual], spans)
    del out
    original = generate(model, processor.tokenizer, **inputs)
    return ids, vectors, positions, {"prompt": question, "original": original}


def predict(model, tokenizer, ids, vectors, positions):
    keep = torch.tensor(positions, device=ids.device)
    short = shorten(ids, model.config.image_token_id, keep, len(vectors))[None]
    if len(keep) != K or short.shape[1] != len(ids) - 64 + K:
        raise ValueError("Unexpected compressed sequence length")
    return generate(model, tokenizer, input_ids=short, attention_mask=torch.ones_like(short),
                    image_hidden_states=vectors[keep][None])


def evaluate_scene(model, processor, spec):
    image, counts = render_scene(spec)
    pair = [collect(model, processor, image, noun) for noun in SHAPES]
    cases = {}
    for index, (ids, vectors, selections, case) in enumerate(pair):
        cache = {}

        def answer(indices):
            key = tuple(indices)
            if key not in cache:
                cache[key] = predict(model, processor.tokenizer, ids, vectors, indices)
            return cache[key]

        other = pair[1 - index][2]
        case["methods"] = {
            key: {"keep": selections[key], "answer": answer(selections[key]),
                  "swapped": answer(other[key])} for key in METHODS
        }
        cases[SHAPES[index]] = case
    return {**spec, "pixel_counts": counts, "cases": cases}


@torch.inference_mode()
def run(args):
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    model = Idefics3ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True,
        dtype=dtype, attn_implementation="eager",
    ).to(args.device).eval()
    report = {
        "model": "HuggingFaceTB/SmolVLM-256M-Instruct",
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "transformers": transformers.__version__, "pillow": pillow_version},
        "dtype": str(dtype), "layer_zero_based": LAYER, "keep_count": K,
        "colors": COLORS, "centers": CENTERS, "scenes": [],
    }
    specs = list(scenes())
    if args.limit is not None:
        if not 1 <= args.limit <= len(specs):
            raise ValueError("limit must be in [1,48]")
        specs = specs[:args.limit]
    for n, spec in enumerate(specs, 1):
        report["scenes"].append(evaluate_scene(model, processor, spec))
        print(f"{n}/{len(specs)} {spec['id']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local SmolVLM-256M-Instruct folder")
    parser.add_argument("--limit", type=int, help="Only run the first N scenes for debugging")
    parser.add_argument("--device", choices=["cuda", "cpu"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/paired.json"))
    run(parser.parse_args())
