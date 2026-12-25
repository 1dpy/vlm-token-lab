"""Capture and independently replay one decoder layer in a single unpadded prefill."""
import argparse
import json
from pathlib import Path

import torch
from .head_study import HEADS, load_model, save, split
from .paired import SHAPES, text_spans
from .probe import encode
from .spatial import render


def rotate(tensor, cos, sin):
    first, last = tensor.chunk(2, dim=-1)
    return tensor * cos[:, None] + torch.cat([-last, first], dim=-1) * sin[:, None]


def replay(q, k, v, cos, sin):
    """RoPE, grouped-query expansion, causal softmax, and weighted retrieval."""
    if k.shape != v.shape or q.shape[1] % k.shape[1] or q.shape[2:] != k.shape[2:]:
        raise ValueError("Incompatible Q, K, V shapes")
    groups = q.shape[1] // k.shape[1]
    q, k = rotate(q, cos, sin), rotate(k, cos, sin)
    raw = q @ k.repeat_interleave(groups, dim=1).transpose(-2, -1)
    scores = raw * (q.shape[-1] ** -0.5)
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    probs = torch.softmax(scores.masked_fill(future, -torch.inf), dim=-1, dtype=torch.float32).to(q.dtype)
    weighted = probs @ v.repeat_interleave(groups, dim=1)
    return scores, probs, weighted, q, k


def capture(model, inputs, layer):
    target = model.model.text_model.layers[layer]
    attn = target.self_attn
    saved, handles = {}, []

    def remember(name, module):
        def store(_, args, output):
            saved[name] = output
        handles.append(module.register_forward_hook(store))

    def before(_, args, kwargs):
        saved["rope"] = kwargs["position_embeddings"]

    def before_projection(_, args):
        saved["concat"] = args[0]

    try:
        for name in ("q", "k", "v", "o"):
            remember(name, getattr(attn, name + "_proj"))
        remember("norm", target.input_layernorm)
        remember("mlp", target.mlp)
        remember("vision", model.model.vision_model)
        handles.append(attn.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(attn.o_proj.register_forward_pre_hook(before_projection))
        out = model(**inputs, output_attentions=True, use_cache=False,
                    output_hidden_states=True, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    return out, saved


def inspect(model, proc, spec, layer, shape):
    image, _ = render(spec)
    prompt, spans = text_spans(proc.tokenizer, shape)
    inputs, rows = encode(proc, image, prompt, model.device, model.dtype)
    ids = inputs["input_ids"][0]
    pos = rows.start + spans["noun"].start
    if spans["noun"].stop - spans["noun"].start != 1 or not inputs["attention_mask"].all():
        raise ValueError("Need a one-token noun and an unpadded sequence")
    out, buf = capture(model, inputs, layer)
    width = model.model.text_model.layers[layer].self_attn.head_dim
    q, k, v = [buf[name].view(1, len(ids), -1, width).transpose(1, 2) for name in "qkv"]
    scores, probs, weighted, rq, rk = replay(q, k, v, *buf["rope"])
    concatenated = weighted.transpose(1, 2).reshape(1, len(ids), -1)
    residual = out.hidden_states[layer] + buf["o"] + buf["mlp"]
    checks = {}
    for label, manual, observed in (
        ("attention", probs, out.attentions[layer]),
        ("heads_to_output", concatenated, buf["concat"]),
        ("residual", residual, out.hidden_states[layer + 1]),
    ):
        torch.testing.assert_close(manual, observed, atol=0.001, rtol=0.001)
        checks[label] = float((manual.float() - observed.float()).abs().max())
    vis = (ids == model.config.image_token_id).nonzero().flatten()
    assert vis.numel() == 64 and vis.max() < pos
    # Export a single noun row per head. Other tokens remain in the softmax denominator.
    heads = []
    for h in range(q.shape[1]):
        g = h // (q.shape[1] // k.shape[1])
        p = probs[0, h, pos].float()
        heads.append({
            "kv": g, "score": scores[0, h, pos, vis].tolist(),
            "prob": p[vis].tolist(), "value0": v[0, g, vis, 0].tolist(),
            "visual_mass": float(p[vis].sum()), "total_mass": float(p.sum()),
            "query_first4": rq[0, h, pos, :4].tolist(),
            "output0": float(weighted[0, h, pos, 0]),
            "image_sum0": float((p[vis] * v[0, g, vis, 0]).sum()),
            "all_sum0": float((p * v[0, g, :, 0]).sum()),
        })
    shapes = {key: list(t.shape) for key, t in {
        "pixels": inputs["pixel_values"], "encoder": buf["vision"].last_hidden_state,
        "connector": out.image_hidden_states, "hidden": buf["norm"],
        "q": rq, "k": rk, "v": v, "attention": probs, "concat": concatenated,
        "block_output": residual, "logits": out.logits,
    }.items()}
    return {"prompt": prompt, "noun_index": pos, "shapes": shapes, "errors": checks, "heads": heads}


@torch.inference_mode()
def run(args):
    chosen = json.loads((args.output / "calibration.json").read_text(encoding="utf-8"))["head_ids_zero_based"]
    layer, head = divmod(chosen[0], HEADS)
    model, proc = load_model(args.model, args.device)
    spec = split()[1][0]
    config = model.config
    result = {
        "spec": spec, "layer_zero_based": layer, "head_zero_based": head,
        "params": sum(p.numel() for p in model.parameters()),
        "model": type(model).__name__, "decoder": type(model.model.text_model).__name__,
        "vision_layers": config.vision_config.num_hidden_layers,
        "vision_patch": config.vision_config.patch_size, "merge_side": config.scale_factor,
        "text_layers": len(model.model.text_model.layers),
        "mlp_hidden": config.text_config.intermediate_size,
        "cases": {shape: inspect(model, proc, spec, layer, shape) for shape in SHAPES},
    }
    save(args.output / "trace.json", result)
    print(result["cases"]["square"]["shapes"])
    print([case["errors"] for case in result["cases"].values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/heads"))
    run(parser.parse_args())
