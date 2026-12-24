"""Minimal two-pass diagnostic. A full forward is used to collect attention.

This is not a latency benchmark. The second pass consumes genuinely fewer
visual embeddings, but the diagnostic pass is deliberately left unoptimized.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

from .compression import fuse, select, shorten


QUESTIONS = (
    ("What color is the square? Answer with one word.", "red"),
    ("What color is the circle? Answer with one word.", "blue"),
)


def fixture():
    # Reproducible synthetic test input without external photos or annotations.
    img = Image.new("RGB", (512, 512), "white")
    pen = ImageDraw.Draw(img)
    pen.rectangle((32, 160, 223, 351), fill="red")
    pen.ellipse((288, 160, 479, 351), fill="blue")
    return img


def encode(processor, image, question, device, dtype):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    ids = inputs["input_ids"][0]
    q = processor.tokenizer.encode(question, add_special_tokens=False)
    tokens = ids.tolist()
    positions = [i for i in range(len(tokens) - len(q) + 1)
                 if tokens[i:i + len(q)] == q]
    if len(positions) != 1:
        raise RuntimeError("Could not isolate question tokens in the chat template")
    return inputs, slice(positions[0], positions[0] + len(q))


def generate(model, tokenizer, **inputs):
    seq = model.generate(**inputs, do_sample=False, max_new_tokens=8, use_cache=True)
    suffix = seq[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(suffix, skip_special_tokens=True).strip()


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    model = Idefics3ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True,
        dtype=dtype, attn_implementation="eager",
    ).to(device).eval()
    image_id = model.config.image_token_id
    image = fixture()
    cases = []
    selections = []
    for question, expected in QUESTIONS:
        inputs, question_slice = encode(processor, image, question, device, dtype)
        ids = inputs["input_ids"][0]
        visual = ids == image_id
        out = model(**inputs, output_attentions=True, use_cache=False, return_dict=True)
        vectors = out.image_hidden_states[0]
        if vectors.shape[0] != 64 or visual.sum() != 64:
            raise ValueError("expected a single 8 x 8 grid")
        # Average only the question rows, excluding assistant and formatting tokens.
        if not 0 <= args.layer < len(out.attentions):
            raise ValueError("layer index outside text decoder")
        layer_scores = torch.stack([
            att[0, :, question_slice, :].float()[:, :, visual].mean(dim=(0, 1))
            for att in out.attentions
        ])
        ranked = layer_scores.argsort(descending=True, stable=True)[:, :args.count]
        selections.append(torch.zeros_like(layer_scores, dtype=torch.bool).scatter_(1, ranked, True))
        scores = layer_scores[args.layer]
        chosen = select(scores, count=args.count)
        del out
        original = generate(model, processor.tokenizer, **inputs)
        cases.append((question, expected, ids, vectors, chosen, original, scores))

    results = []
    for i, (question, expected, ids, vectors, chosen, original, scores) in enumerate(cases):
        other = cases[1 - i][4]
        merged = fuse(vectors, chosen, grid=(8, 8), threshold=args.threshold)
        answers = {"original": original}
        for name, indices, embeddings in (
            ("replay_full", torch.arange(64, device=device), vectors),
            ("pruned", chosen, vectors[chosen]),
            ("merged", chosen, merged.features),
            ("swapped", other, vectors[other]),
        ):
            short = shorten(ids, image_id, indices, 64)[None]
            assert short.shape[1] == len(ids) - 64 + len(embeddings)
            answers[name] = generate(model, processor.tokenizer, input_ids=short,
                                     attention_mask=torch.ones_like(short),
                                     image_hidden_states=embeddings[None])
        if original != answers["replay_full"]:
            raise RuntimeError("Full feature replay changed the native answer")
        results.append({
            "question": question, "expected": expected, "answers": answers,
            "kept_indices": chosen.tolist(), "merged_count": int((merged.owner >= 0).sum()) - len(chosen),
            "attention_mass_kept": round(float(scores[chosen].sum() / scores.sum()), 5),
            "adaptive_count_at_65pct_mass": len(select(scores, mass=0.65)),
        })
    common = len(set(results[0]["kept_indices"]) & set(results[1]["kept_indices"]))
    overlaps = (selections[0] & selections[1]).sum(dim=1).tolist()
    assert common == overlaps[args.layer]
    report = {
        "scope": "Synthetic two-question smoke test only; no timing or benchmark claims.",
        "model": "HuggingFaceTB/SmolVLM-256M-Instruct", "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": str(dtype), "layer_zero_based": args.layer, "similarity_threshold": args.threshold,
        "original_count": 64, "keep_count": args.count, "shared_count": common, "cases": results,
        "shared_count_by_layer": overlaps,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local SmolVLM-256M-Instruct directory")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--device", choices=["cuda", "cpu"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/probe.json"))
    run(parser.parse_args())
