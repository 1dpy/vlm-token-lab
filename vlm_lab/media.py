"""Multiframe SmolVLM2 diagnostic. Share the vision pass across ablations.

This experiment deliberately measures accuracy and token use, not latency.
Question and neutral probes and all compressed replays are separate calls.
"""
from datetime import timedelta
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch
from num2words import num2words
from PIL import ImageOps
from transformers import AutoProcessor, SmolVLMForConditionalGeneration
from transformers.models.smolvlm.video_processing_smolvlm import (
    DEFAULT_MEDIA_OUTTRO, DEFAULT_VIDEO_INTRO, FRAME_TIMESTAMP_MESSAGE)

from .evidence import Settings, make_plan, apply_plan
from .get_video import MODEL, DATA


def frames_for(name, count=8):
    import av
    with ZipFile(DATA/"tempcompass_videos.zip") as archive:
        stream = BytesIO(archive.read(f"videos/{name}.mp4"))
    with av.open(stream) as container:
        video = container.streams.video[0]
        # Select by actual decoded presentation times, including first and last.
        stamps = np.asarray([float(frame.time) for frame in container.decode(video)])
        if len(stamps) < count or not np.all(np.diff(stamps) > 0):
            raise ValueError("Need distinct frames with increasing timestamps")
        stamps -= stamps[0]
        times = np.linspace(0, stamps[-1], count)
        pick = np.argmin(abs(times[:, None]-stamps[None, :]), axis=1)
        if len(set(pick)) < count:
            pick = np.linspace(0, len(stamps)-1, count).round().astype(int)
    stream.seek(0)
    with av.open(stream) as container:
        images = [f.to_image() for i, f in enumerate(container.decode(video=0)) if i in pick]
    assert len(images) == count
    return images, stamps[pick].tolist()


class VideoRunner:
    def __init__(self, device="cuda"):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=True)
        self.net = SmolVLMForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.float16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa").to(device).eval()
        self.tok = self.proc.tokenizer
        self.image_id = self.net.config.image_token_id

    def prompt(self, question, times):
        p = self.proc
        image = p.fake_image_token+p.global_image_token+p.image_token*64+p.fake_image_token
        if len(times) == 1:
            media = image
        else:
            media = DEFAULT_VIDEO_INTRO.format(frame_count=num2words(len(times)),
                                                video_duration=str(timedelta(seconds=int(times[-1]))))
            for t in times:
                stamp = f"{int(t)//60:02d}:{int(t)%60:02d}"
                media += FRAME_TIMESTAMP_MESSAGE.format(timestamp=stamp)+image
            media += DEFAULT_MEDIA_OUTTRO
        prefix = "<|im_start|>User:" + (" " if len(times) > 1 else "") + media
        end = "<end_of_utterance>\nAssistant:"
        e = self.tok(prefix+question+end, return_offsets_mapping=True, add_special_tokens=False)
        idx = [i for i, (a,b) in enumerate(e.offset_mapping)
               if b > len(prefix) and a < len(prefix)+len(question)]
        ids = torch.tensor(e.input_ids, device=self.device)
        assert int((ids == self.image_id).sum()) == len(times)*64 and idx
        return ids, slice(idx[0], idx[-1]+1)

    def encode(self, images):
        # Same geometry on every frame, so patch IDs remain aligned.
        ims = [ImageOps.pad(im.convert("RGB"), (512,512), color=(128,128,128)) for im in images]
        pixels = np.stack([np.array(im) for im in ims])
        values = torch.as_tensor(pixels, device=self.device).permute(0,3,1,2).float()/127.5-1.
        pixels = values.to(self.net.dtype).unsqueeze(0)
        visual = self.net.get_image_features(pixel_values=pixels)
        return visual.reshape(len(images)*64, -1), pixels

    def score(self, ids, span, visual):
        # Read queries at the sixth language layer, computing only the first five
        # complete layers. This implementation is specific to SmolVLM2-256M.
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
        lm = self.net.model.text_model
        x = lm.embed_tokens(ids[None])
        mask = ids == self.image_id
        x[0, mask] = visual
        positions = torch.arange(len(ids), device=self.device)[None]
        rope = lm.rotary_emb(x, positions)
        for layer in lm.layers[:5]:
            x = layer(x, attention_mask=None, position_ids=positions, position_embeddings=rope)
        block = lm.layers[5]
        x = block.input_layernorm(x)
        attn = block.self_attn
        def heads(y):
            return y.reshape(1, len(ids), -1, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(heads(attn.q_proj(x)), heads(attn.k_proj(x)), *rope)
        k = repeat_kv(k[:, :, mask], attn.num_key_value_groups)
        a = (q[:, :, span] @ k.transpose(-1, -2))*attn.scaling
        return a.float().softmax(-1).mean((0,1,2)).cpu().numpy()

    def inputs(self, ids, visual, keep):
        positions = torch.where(ids == self.image_id)[0]
        mask = ids != self.image_id
        mask[positions[keep]] = True
        short = ids[mask]
        assert int((short == self.image_id).sum()) == visual.size(0)
        assert torch.equal(short[short != self.image_id], ids[ids != self.image_id])
        return dict(input_ids=short[None], image_hidden_states=visual[None],
                    attention_mask=torch.ones_like(short[None]))

    def predict(self, args, choices):
        if choices:
            codes = [self.tok.encode(" "+label, add_special_tokens=False) for label in choices]
            assert all(len(c) == 1 for c in codes), codes
            logits = self.net(**args, use_cache=False, logits_to_keep=1).logits[0,-1]
            values = logits[[c[0] for c in codes]].float()
            return choices[int(values.argmax())], values.tolist()
        output = self.net.generate(**args, do_sample=False, max_new_tokens=6)
        return self.tok.decode(output[0,args["input_ids"].size(1):], skip_special_tokens=True).strip(), []

    @torch.inference_mode()
    def run(self, images, times, question, choices="", verify=False):
        assert len(images) == len(times)
        grid = (len(images),8,8)
        visual, pixels = self.encode(images)
        ids, span = self.prompt(question, times)
        ctrl = "Describe this video." if len(times) > 1 else "Describe this image."
        reference, refspan = self.prompt(ctrl, times)
        q = self.score(ids, span, visual)
        neutral = self.score(reference, refspan, visual)
        paired = make_plan(visual, q, neutral, grid)
        k = len(paired.kept)
        plans = {"full": None,
                 "single": make_plan(visual, q, neutral, grid, budget=k, pairs=False, fuse=False),
                 "pair": make_plan(visual, q, neutral, grid, budget=k, fuse=False),
                 "merge": make_plan(visual, q, neutral, grid, budget=k, pairs=False),
                 "joint": paired,
                 "unguarded": make_plan(visual, q, neutral, grid, Settings(max_loss=1.), budget=k)}
        if len(images) > 1:
            plans["frame"] = make_plan(visual, q, neutral, grid, budget=k, pairs=False, fuse=False,
                                        temporal=False, per_frame=True)
        assert plans["pair"].kept == paired.kept
        assert plans["single"].kept == plans["merge"].kept
        result = {}
        for tag, plan in plans.items():
            keep = plan.kept if plan else list(range(len(visual)))
            features = apply_plan(visual, plan) if plan else visual
            pred, logits = self.predict(self.inputs(ids, features, keep), choices)
            result[tag] = dict(pred=pred, logits=logits, kept=keep, links=plan.links if plan else [],
                               swaps=plan.swaps if plan else [])
        if verify:
            direct = dict(input_ids=ids[None], pixel_values=pixels, attention_mask=torch.ones_like(ids[None]))
            ref, ref_logits = self.predict(direct, choices)
            assert ref == result["full"]["pred"] and ref_logits == result["full"]["logits"]
        return dict(timestamp=times, k=k, full_replay_checked=verify, score=paired.score.tolist(),
                    response=paired.response.round(6).tolist(), results=result)
