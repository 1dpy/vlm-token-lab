"""LLaVA-1.5-7B batch-one inference with a single prefill and aligned KV cache."""
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, DynamicCache, LlavaForConditionalGeneration
from transformers.models.llama.modeling_llama import rotate_half

from .policy import PATCHES, Policy, merge, question_score, select, uniform, visionzip

MODES = ("full", "uniform", "zip", "fixed", "swap", "adaptive", "fusion")
SUFFIX = "\nAnswer the question using a single word or phrase. ASSISTANT:"


@contextmanager
def capture(*modules):
    saved = {}
    handles = [m.register_forward_hook(lambda mod, args, output: saved.update({mod: output}))
               for m in modules]
    try:
        yield saved
    finally:
        for handle in handles:
            handle.remove()


def square(image):
    rgb = image.convert("RGB")
    edge = max(rgb.size)
    result = Image.new("RGB", (edge, edge), (122, 116, 104))
    result.paste(rgb, ((edge-rgb.width)//2, (edge-rgb.height)//2))
    return result


def shrink(cache, indices, depth):
    for layer in cache.layers[:depth]:
        layer.keys = layer.keys.index_select(-2, indices)
        layer.values = layer.values.index_select(-2, indices)


class Runner:
    def __init__(self, path=Path("models/llava")):
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"])
        self.net = LlavaForConditionalGeneration.from_pretrained(
            path, local_files_only=True, device_map={"": 0}, dtype=torch.float16,
            quantization_config=quant, attn_implementation="sdpa").eval()
        self.model = self.net.model
        self.lm = self.model.language_model
        assert len(self.lm.layers) == 32 and self.lm.config._attn_implementation == "sdpa"
        assert self.model.vision_tower.dtype == torch.float16
        assert self.lm.layers[0].self_attn.q_proj.__class__.__name__ == "Linear4bit"

    def prepare(self, image, question):
        if not question.strip() or "<image>" in question or len(question) > 500:
            raise ValueError("One short question required")
        prefix = "USER: " + "<image>" * PATCHES + "\n"
        encoded = self.proc.tokenizer(prefix + question + SUFFIX, return_offsets_mapping=True)
        ids = encoded.input_ids
        first = ids.index(self.net.config.image_token_index)
        assert ids.count(self.net.config.image_token_index) == PATCHES
        qrows = [i for i, (a, b) in enumerate(encoded.offset_mapping)
                 if b > len(prefix) and a < len(prefix)+len(question)]
        assert qrows and qrows[0] >= first+PATCHES
        pixels = self.proc.image_processor(images=square(image), return_tensors="pt").pixel_values
        return (torch.tensor([ids], device="cuda"), pixels.to("cuda", torch.float16),
                first, slice(qrows[0], qrows[-1]+1))

    def vision(self, pixels, scoring):
        tower = self.model.vision_tower
        attn = tower.vision_model.encoder.layers[-2].self_attn
        with capture(*([attn.q_proj, attn.k_proj] if scoring else [])) as raw:
            result = tower(pixels, output_hidden_states=True).hidden_states[-2][0]
        if not scoring:
            return result, None, None
        keys = raw[attn.k_proj].view(577, attn.num_heads, -1).transpose(0, 1)
        cls = raw[attn.q_proj][0, 0].view(attn.num_heads, 1, -1)
        weights = ((cls * attn.scale) @ keys.transpose(-1, -2)).softmax(-1)
        return result, weights[:, 0, 1:].sum(0), keys[:, 1:].mean(0)

    def step(self, x, cache, pos, start=0, end=32):
        rope = self.lm.rotary_emb(x, pos[None])
        for layer in self.lm.layers[start:end]:
            x = layer(x, attention_mask=None, position_ids=pos[None], position_embeddings=rope,
                      past_key_values=cache, use_cache=True)
        return x

    @torch.inference_mode()
    def run(self, image, question, mode="full", cfg=Policy(), budget=192, override=None,
            limit=6, profile=False, score_only=False, *, guide=None, matched_count=None):
        if mode not in MODES or (mode == "swap") != (override is not None):
            raise ValueError("Specify an override only for swap")
        if guide is not None and (mode != "adaptive" or score_only):
            raise ValueError("Contrast selection requires adaptive answer generation")
        if matched_count is not None and (mode not in ("adaptive","fusion") or score_only or
                                          not cfg.minimum <= matched_count <= cfg.maximum):
            raise ValueError("Invalid matched count for image ablation")
        budget_check = None
        if not 1 <= limit <= 32:
            raise ValueError("Invalid answer length")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stages = {}

        def mark(name):
            if profile:
                torch.cuda.synchronize()
                stages[name] = (time.perf_counter() - start)*1000

        ids, pixels, first, qrows = self.prepare(image, question)
        device = ids.device
        mark("prepare")
        hidden, sal, metric = self.vision(pixels, mode not in ("full", "uniform"))
        mark("vision")
        kept = torch.arange(PATCHES, device=device)
        visual = hidden[1:]
        count = PATCHES
        if mode == "zip":
            visual, kept = visionzip(hidden, sal, metric, budget)
            count = budget
        elif mode == "uniform":
            kept = uniform(budget, device)
            visual, count = visual[kept], budget
        projected = self.model.multi_modal_projector(visual[None])
        tokens = self.lm.embed_tokens(ids)
        end = first+PATCHES
        x = torch.cat((tokens[:, :first], projected, tokens[:, end:]), 1)
        cache = DynamicCache(config=self.lm.config)
        positions = torch.arange(x.size(1), device=device)
        next_pos = len(positions)
        depth = 0
        fused = 0
        plan = None
        mark("project")
        if mode in ("adaptive", "fusion", "fixed", "swap"):
            depth = cfg.depth
            attn = self.lm.layers[depth-1].self_attn
            with capture(attn.q_proj) as saved:
                x = self.step(x, cache, positions, end=depth)
            mark("shallow")
            q = saved[attn.q_proj][:, qrows].reshape(1, -1, 32, attn.head_dim).transpose(1, 2)
            cos, sin = self.lm.rotary_emb(x, positions[qrows][None])
            q = q*cos[:, None] + rotate_half(q)*sin[:, None]
            keys = cache.layers[depth-1].keys[:, :, first:end]
            scores = question_score(q, keys, sal, cfg)
            if score_only:
                return scores.cpu()
            if matched_count is not None:
                # Calibration used CPU float32 cumulative sums. Inspect both
                # paths before replaying the exact, pre-recorded integer K.
                budget_check = {}
                for key, s in (("cpu", scores.cpu()), ("device", scores)):
                    ranked = s[torch.argsort(s, descending=True, stable=True)]
                    cdf = (ranked.float()/ranked.float().sum()).cumsum(0)
                    k = int(((cdf < cfg.mass).sum()+1).clamp(cfg.minimum, cfg.maximum))
                    budget_check[key] = dict(count=k, boundary=float(cdf[matched_count-1]),
                                             previous=float(cdf[matched_count-2]))
            if guide is not None:
                # Keep the established budget rule. Only the locations and
                # source-to-destination assignments differ across ablations.
                raw = question_score(q, keys, sal, replace(cfg, prior=0.))
                plan = guide.select(visual, raw, matched_count or len(select(scores, cfg)))
                kept = torch.tensor(plan.kept, device=device, dtype=torch.long)
            elif mode == "swap":
                if len(override) != budget or len(set(override)) != budget or min(override) < 0 or max(override) >= PATCHES:
                    raise ValueError("Invalid swapped patches")
                kept = torch.tensor(sorted(override), device=device)
            else:
                kept = select(scores, cfg, budget if mode == "fixed" else matched_count)
            count = len(kept)
            indices = torch.cat([positions[:first], first+kept, positions[end:]])
            positions = indices
            shrink(cache, indices, depth)
            old = x[0, first:end]
            x = x.index_select(1, indices)
            if plan is not None and plan.links:
                from .evidence import apply_plan
                x[0, first:first+count] = apply_plan(old, plan)
                fused = len(plan.links)
            elif mode == "fusion":
                values, fused = merge(old, visual, kept, cfg)
                x[0, first:first+count] = values
            del old, saved, q, keys
            mark("select")
        x = self.step(x, cache, positions, start=depth)
        token = self.net.lm_head(self.lm.norm(x[:, -1:])).argmax(-1)
        torch.cuda.synchronize()
        ttft = (time.perf_counter()-start)*1000
        generated = [token.item()]
        assert all(layer.keys.size(-2) == len(positions) for layer in cache.layers)
        for j in range(limit-1):
            if generated[-1] == self.proc.tokenizer.eos_token_id:
                break
            x = self.step(self.lm.embed_tokens(token), cache, positions.new_tensor([next_pos+j]))
            token = self.net.lm_head(self.lm.norm(x)).argmax(-1)
            generated.append(token.item())
        elapsed = (time.perf_counter()-start)*1000
        result = dict(prediction=self.proc.tokenizer.decode(generated, skip_special_tokens=True).strip(),
                    ids=generated, kept=kept.tolist(), count=count, fused=int(fused),
                    ttft=round(ttft, 3), elapsed=round(elapsed, 3),
                    mib=round(torch.cuda.max_memory_allocated()/2**20, 2), stages=stages)
        if plan is not None:
            result.update(links=plan.links, swaps=plan.swaps, response=plan.response.tolist(),
                          score=plan.score.tolist())
        if budget_check is not None:
            result["budget_check"] = budget_check
        return result

    @torch.inference_mode()
    def reference(self, image, question):
        batch = self.proc(text="USER: <image>\n"+question+SUFFIX, images=square(image),
                          return_tensors="pt").to("cuda", torch.float16)
        ids, pixels, _, _ = self.prepare(image, question)
        assert torch.equal(ids, batch.input_ids) and torch.equal(pixels, batch.pixel_values)
        result = self.net.generate(**batch, max_new_tokens=6, do_sample=False, use_cache=True)
        return result[0, ids.size(1):].tolist()
