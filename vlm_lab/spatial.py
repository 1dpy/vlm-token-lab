"""Experiment 03. Same centers and colors at two sizes, fixed token budget."""
import argparse
import json
import platform
import random
from itertools import permutations
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageDraw, __version__ as pillow_version
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

from .compression import fuse, select, shorten
from .paired import COLORS, K, LAYER, SHAPES, local_top_two, text_spans
from .probe import encode, generate

SEED = 31027
SIZES = (96, 192)


def scenes(seed=SEED):
    rng = random.Random(seed)
    for layout, pair in enumerate(list(permutations(COLORS, 2)) * 2, start=1):
        while True:
            x, y, u, v = [rng.randint(100, 412) for _ in range(4)]
            if max(abs(x-u), abs(y-v)) >= max(SIZES) + 8:
                break
        for size in SIZES:
            yield {"layout": layout, "size": size, "square": pair[0], "circle": pair[1],
                   "centers": {"square": [x, y], "circle": [u, v]}}


def render(spec):
    image = Image.new("RGB", (512, 512), "white")
    counts = {}
    r = spec["size"] // 2
    for name, (x, y) in spec["centers"].items():
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        paint = draw.rectangle if name == "square" else draw.ellipse
        paint((x-r, y-r, x+r-1, y+r-1), fill=255)
        image.paste(COLORS[spec[name]], (0, 0, 512, 512), mask)
        counts[name] = [mask.crop((i, j, i+64, j+64)).histogram()[255]
                        for j in range(0, 512, 64) for i in range(0, 512, 64)]
    return image, counts


def normalize(scores):
    if not torch.isfinite(scores).all() or (scores < 0).any() or scores.sum() <= 0:
        raise ValueError("Expected finite, nonnegative attention with nonzero total")
    return scores / scores.sum()


def rank_positions(attention, spans):
    """[heads, question tokens, visual tokens] -> a vector of 64 scores per rule."""
    if attention.ndim != 3 or attention.size(-1) != 64:
        raise ValueError("Expected attention over an 8 x 8 grid")
    full = attention.float().mean((0, 1))
    noun = attention[:, spans["noun"], :].float().mean((0, 1))
    prefix = attention[:, :spans["noun"].start, :].float().mean((0, 1))
    delta = normalize(noun) - normalize(prefix)
    cells = torch.arange(64, device=attention.device)
    even = (cells // 8 + cells % 8) % 2 == 0
    keep = {
        "even": cells[even], "odd": cells[~even],
        "global": select(full, count=K), "local": local_top_two(full),
        "noun": local_top_two(noun), "delta": local_top_two(delta),
    }
    return keep, delta


def inspect_question(model, processor, image, shape):
    prompt, spans = text_spans(processor.tokenizer, shape)
    inputs, rows = encode(processor, image, prompt, model.device, model.dtype)
    ids = inputs["input_ids"][0]
    mask = ids == model.config.image_token_id
    out = model(**inputs, output_attentions=True, use_cache=False, return_dict=True)
    att = out.attentions[LAYER]
    window = att[0, :, rows, :][:, :, mask]
    vectors = out.image_hidden_states[0]
    keep, delta = rank_positions(window, spans)
    if vectors.shape[0] != 64 or mask.sum() != 64:
        raise RuntimeError("Expected exactly one grid")
    trace = {
        "pixels": list(inputs["pixel_values"].shape),
        "input_ids": list(inputs["input_ids"].shape),
        "visual_vectors": list(vectors.shape),
        "layer_attention": list(att.shape),
        "question_to_image": list(window.shape),
        "scores": list(delta.shape),
        "kept_vectors": list(vectors[keep["delta"]].shape),
        "compressed_ids": list(shorten(ids, model.config.image_token_id, keep["delta"], 64)[None].shape),
        "question_tokens": processor.tokenizer.convert_ids_to_tokens(ids[rows].tolist()),
    }
    del out
    original = generate(model, processor.tokenizer, **inputs)
    return {"ids": ids, "vectors": vectors, "keep": keep, "prompt": prompt,
            "original": original, "trace": trace, "delta": delta.tolist()}


def evaluate(model, processor, spec):
    image, counts = render(spec)
    pair = [inspect_question(model, processor, image, s) for s in SHAPES]
    cases = {}
    for i, shape in enumerate(SHAPES):
        q = pair[i]
        methods = {}
        masks = dict(q["keep"], fused=q["keep"]["delta"], swapped=pair[1-i]["keep"]["delta"])
        for name, keep in masks.items():
            short = shorten(q["ids"], model.config.image_token_id, keep, 64)[None]
            if name == "fused":
                result = fuse(q["vectors"], keep, grid=(8, 8), threshold=0.8, radius=1)
                features = result.features
                owners = result.owner.tolist()
            else:
                features = q["vectors"][keep]
            if short.shape[-1] != q["ids"].numel() - 64 + K or len(features) != K:
                raise RuntimeError("Image slots and visual embeddings are inconsistent")
            answer = generate(model, processor.tokenizer, input_ids=short,
                              attention_mask=torch.ones_like(short),
                              image_hidden_states=features[None])
            methods[name] = {"keep": keep.tolist(), "answer": answer}
        cases[shape] = {"prompt": q["prompt"], "original": q["original"],
                        "methods": methods, "delta": q["delta"], "owners": owners}
    return {**spec, "pixel_counts": counts, "cases": cases}, [q["trace"] for q in pair]


@torch.inference_mode()
def run(args):
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    model = Idefics3ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, dtype=dtype,
        attn_implementation="eager",
    ).to(args.device).eval()
    report = {
        "model": "HuggingFaceTB/SmolVLM-256M-Instruct", "seed": SEED, "colors": COLORS,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "transformers": transformers.__version__, "pillow": pillow_version},
        "dtype": str(dtype), "layer_zero_based": LAYER, "keep_count": K, "scenes": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    specs = list(scenes())[:args.layouts * 2]
    for n, spec in enumerate(specs, 1):
        result, trace = evaluate(model, processor, spec)
        if n == 1:
            print(trace[0], flush=True)
            report["trace"] = trace
        if report["trace"] != trace:
            raise RuntimeError("Input layout changed across images")
        report["scenes"].append(result)
        print(f"{n}/{len(specs)} layout {spec['layout']} size {spec['size']}", flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layouts", type=int, choices=range(1, 25), default=24)
    parser.add_argument("--output", type=Path, default=Path("runs/spatial.json"))
    run(parser.parse_args())
