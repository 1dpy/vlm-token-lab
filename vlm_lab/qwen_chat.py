"""Local Qwen chat and an opt-in, matched-input compression comparison.

One visual item, batch size one, unpadded SDPA. The follow-up context uses
the full answers on both paths. Only the current visual encoding is cached.
"""
from dataclasses import dataclass
import time

import numpy as np
import torch
from transformers import (AutoProcessor, BitsAndBytesConfig, DynamicCache,
                          Qwen2_5_VLForConditionalGeneration, RepetitionPenaltyLogitsProcessor)
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb, repeat_kv)

from .chat_io import messages
from .evidence import apply_plan, make_plan
from .get_qwen import MODEL, available
from .llava import capture, shrink
from .studio_io import InvalidMedia
from .temporal import residuals

SCORE_LAYER, CUT = 4, 16
CONTEXT = 3584
MODEL_NAME = "Qwen2.5-VL-3B-Instruct · NF4"


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@dataclass
class Visual:
    values: torch.Tensor
    thw: torch.Tensor
    grid: tuple


def media_batch(proc, kind, frames):
    video = kind=="video"
    if len(frames)!=(8 if video else 1) or any(f.size!=frames[0].size for f in frames):
        raise InvalidMedia("请使用分辨率固定的图片或视频。")
    w,h = frames[0].size
    if max(w,h)>40*min(w,h):
        raise InvalidMedia("画面过窄，请先裁剪到常规宽高比。")
    # Limit the visual length before the vision encoder sees a UHD input.
    max_area = (160 if video else 672)*28*28
    min_area = (72 if video else 384)*28*28
    opts = dict(return_tensors="pt", min_pixels=min_area, max_pixels=max_area)
    if video:
        return proc.video_processor(videos=[np.stack([np.asarray(f) for f in frames])],
                                    do_sample_frames=False, **opts)
    return proc.image_processor(images=frames, **opts)


def prompt(proc, kind, count, times, question, history):
    """Insert the visual span once, even after dropping old turns to fit the context."""
    marker = proc.image_token if kind=="image" else proc.video_token
    code = proc.image_token_id if kind=="image" else proc.video_token_id
    history = list(history)
    while True:
        text = proc.apply_chat_template(messages(kind,question,history,times),
                                        tokenize=False,add_generation_prompt=True)
        if text.count(marker)!=1:
            raise InvalidMedia("素材占位符数量异常，请新建对话。")
        expanded = text.replace(marker,marker*count,1)
        enc = proc.tokenizer(expanded,return_offsets_mapping=True,add_special_tokens=False)
        if len(enc.input_ids)<=CONTEXT:
            break
        if not history:
            raise InvalidMedia("问题太长，请缩短后再试。")
        history.pop(0)
    first = enc.input_ids.index(code)
    # A question like "assistant" also occurs in the generation prefix.
    right = expanded.rindex("<|im_end|>")
    left = right-len(question)
    if expanded[left:right]!=question:
        raise InvalidMedia("无法定位当前问题，请检查输入。")
    rows = [i for i,(a,b) in enumerate(enc.offset_mapping) if b>left and a<right]
    if (not rows or rows[0]<first+count or enc.input_ids.count(code)!=count
            or enc.input_ids[first:first+count]!=[code]*count):
        raise InvalidMedia("无法定位当前问题，请检查输入。")
    return torch.tensor([enc.input_ids]),first,slice(rows[0],rows[-1]+1),len(history)


def position_ids(model, ids, kind, thw, times, first, grid):
    # Keep the native 3-axis RoPE layout. Version 4.56.2 casts seconds per
    # temporal group to an integer. Restore real group times for short clips.
    kwargs = {kind+"_grid_thw":thw.cpu()}
    pos,_ = model.get_rope_index(input_ids=ids,**kwargs)
    if kind=="video":
        t,h,w = grid
        if len(times)!=2*t:
            raise ValueError("Expected two frames per temporal group")
        centers = np.asarray(times).reshape(t,2).mean(1)
        ticks = np.rint((centers-centers[0])*model.config.vision_config.tokens_per_second)
        block = pos[:,0,first:first+t*h*w]
        before = block.max().item()
        block[0] = first + torch.as_tensor(ticks,dtype=pos.dtype).repeat_interleave(h*w)
        pos[:,0,first+t*h*w:] += block.max().item()-before
    return pos


def score(attn, raw_q, cache, rotary, span, first, count):
    q = raw_q[:,span].reshape(1,-1,attn.num_heads,attn.head_dim).transpose(1,2)
    cos,sin = (r[:,:,span] for r in rotary)
    q,_ = apply_multimodal_rotary_pos_emb(q,q,cos,sin,attn.rope_scaling["mrope_section"])
    keys = cache.layers[SCORE_LAYER-1].keys[:,:,first:first+count]
    keys = repeat_kv(keys,attn.num_key_value_groups)
    probs = ((q @ keys.transpose(-1,-2))*attn.scaling).float().softmax(-1)
    return probs.mean((0,1,2)).cpu().numpy()


def project_merge(hidden, plan, grid):
    """Apply the temporal residual rule to a rectangular grid of two-frame groups."""
    _,rows,cols = grid
    cells = rows*cols
    cross = [(a,b) for a,b,_ in plan.links if a//cells!=b//cells]
    if not cross:
        return apply_plan(hidden,plan),0
    a,b = torch.tensor(cross,device=hidden.device).T
    ref = (a//cells)*cells+b%cells
    values = hidden.float()
    update,_,_ = residuals(values[a]-values[b],values[ref]-values[b],a==ref)
    adjusted = values.clone()
    adjusted[a] = values[b]+update
    return apply_plan(adjusted,plan).to(hidden.dtype),len(cross)


class QwenChat:
    def __init__(self):
        if not available():
            raise InvalidMedia("尚未安装中文模型。请先在项目目录运行 python -m vlm_lab.get_qwen。")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        cfg = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype,
                                 llm_int8_skip_modules=["visual","lm_head"])
        self.proc = AutoProcessor.from_pretrained(MODEL,local_files_only=True,use_fast=True)
        self.net = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL,local_files_only=True,device_map={"":0},dtype=dtype,
            quantization_config=cfg,attn_implementation="sdpa").eval()
        self.model = self.net.model
        self.lm = self.model.language_model
        if (len(self.lm.layers)!=36 or self.lm.has_sliding_layers
                or self.lm.config._attn_implementation!="sdpa"
                or self.net.config.vision_config.spatial_merge_size!=2):
            raise ValueError("Unsupported Qwen configuration")
        self.ends = set(self.net.generation_config.eos_token_id)
        self.penalty = RepetitionPenaltyLogitsProcessor(float(self.net.generation_config.repetition_penalty))

    def encode(self, kind, frames):
        batch = media_batch(self.proc,kind,frames)
        thw = batch[kind+"_grid_thw"]
        t,h,w = map(int,thw[0])
        grid = (t,h//2,w//2)
        if t!=(1 if kind=="image" else 4) or not 1<=np.prod(grid)<=800:
            raise InvalidMedia("素材分辨率超出当前模型的处理范围。")
        if kind=="image":
            values, = self.model.get_image_features(batch.pixel_values.cuda(), thw.cuda())
        else:
            values, = self.model.get_video_features(batch.pixel_values_videos.cuda(), thw.cuda())
        if len(values)!=np.prod(grid):
            raise ValueError("Vision grid mismatch")
        return Visual(values,thw,grid)

    def compact(self, x, pos, first, span, visual, cache):
        n = len(visual.values)
        end = first+n
        rotary = self.lm.rotary_emb(x,pos)
        attn = self.lm.layers[SCORE_LAYER-1].self_attn
        steps = torch.arange(x.size(1),device=x.device)

        def run(h, begin, finish, steps, rope):
            for layer in self.lm.layers[begin:finish]:
                h = layer(h,attention_mask=None,position_ids=steps[None],past_key_values=cache,
                          cache_position=steps,position_embeddings=rope,use_cache=True)[0]
            return h

        with capture(attn.q_proj) as raw:
            x = run(x,0,SCORE_LAYER,steps,rotary)
        weights = score(attn,raw[attn.q_proj],cache,rotary,span,first,n)
        del raw
        plan = make_plan(visual.values,weights,np.ones(n),visual.grid,
                         budget=max(visual.grid[0],(n+1)//2))
        x = run(x,SCORE_LAYER,CUT,steps,rotary)
        kept = torch.tensor(plan.kept,device=x.device)
        take = torch.cat((steps[:first],first+kept,steps[end:]))
        merged,cross = project_merge(x[0,first:end],plan,visual.grid)
        x = x.index_select(1,take)
        x[0,first:first+len(kept)] = merged
        shrink(cache,take,CUT)
        # Cache slots are compact. Each retained token keeps its original 3D position.
        rope = tuple(v.index_select(2,take) for v in rotary)
        x = run(x,CUT,len(self.lm.layers),steps[:len(take)],rope)
        if any(layer.keys.size(-2)!=len(take) for layer in cache.layers):
            raise RuntimeError("KV sequence lengths disagree")
        meta = dict(kept=plan.kept,links=plan.links,swaps=plan.swaps,cross=cross,
                    score_layer=SCORE_LAYER,cut=CUT)
        return self.lm.norm(x[:,-1:]),meta

    def answer(self, ids, embeds, pos, first, span, visual, limit, compact, emit):
        target = "compact" if compact else "full"
        start = stamp()
        cache = DynamicCache(config=self.lm.config)
        info = {}
        if compact:
            h,info = self.compact(embeds,pos,first,span,visual,cache)
        else:
            h = self.lm(inputs_embeds=embeds,attention_mask=torch.ones_like(ids),position_ids=pos,
                        use_cache=True,past_key_values=cache).last_hidden_state[:,-1:]
        # The next text coordinate follows the original, uncompressed prompt.
        next_pos = pos[:,:,-1:]+1
        generated = []
        sequence = ids
        text = ""
        done = False
        for j in range(limit):
            logits = self.net.lm_head(h)[:,0].float()
            token = self.penalty(sequence,logits).argmax(1,keepdim=True)
            k = token.item()
            if j==0:
                first_ms = (time.perf_counter()-start)*1000
            if k in self.ends:
                done = True
                break
            generated.append(k)
            # Decode the full prefix to avoid emitting incomplete UTF-8 byte tokens.
            if j<3 or j%3==2:
                current = self.proc.tokenizer.decode(generated,skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)
                if current and not current.endswith("\ufffd") and current!=text:
                    text = current
                    emit(dict(event="text",target=target,text=text))
            if j+1==limit:
                break
            sequence = torch.cat((sequence,token),1)
            h = self.lm(input_ids=token,position_ids=next_pos+j,past_key_values=cache,
                        use_cache=True).last_hidden_state
        text = self.proc.tokenizer.decode(generated,skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False).strip()
        if not text:
            raise InvalidMedia("模型未返回文字，请换个问法再试。")
        info.update(text=text,tokens=len(generated),limited=not done,first_ms=round(first_ms,2),
                    total_ms=round((stamp()-start)*1000,2))
        emit(dict(event="text",target=target,text=text))
        return info

    @torch.inference_mode()
    def chat(self,kind,frames,times,question,history,limit,compare,memo,emit):
        torch.cuda.reset_peak_memory_stats()
        cached = "visual" in memo
        t = stamp()
        if not cached:
            memo["visual"] = self.encode(kind,frames)
        visual = memo["visual"]
        vision_ms = (stamp()-t)*1000
        ids,first,span,used = prompt(self.proc,kind,len(visual.values),times,question,history)
        pos = position_ids(self.model,ids,kind,visual.thw,times,first,visual.grid).cuda()
        ids = ids.cuda()
        embeds = self.lm.embed_tokens(ids)
        embeds[0,first:first+len(visual.values)] = visual.values.to(embeds.dtype)
        out = dict(model=MODEL_NAME,grid=visual.grid,count=len(visual.values),context=used,
                   times=times,kind=kind,vision_ms=round(vision_ms,2),cache_hit=cached)
        for short in ([False,True] if compare else [False]):
            key = "compact" if short else "full"
            emit(dict(event="stage",stage=key))
            out[key] = self.answer(ids,embeds,pos,first,span,visual,limit,short,emit)
        out["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20,1)
        return out
