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
from .get_grounding import available as detector_ready
from .get_base import available as base_ready, MODEL as BASE
from .grounding import Grounder, describe, target as object_target
from .instances import resolve
from .attributes import description
from .get_siglip import available as matcher_ready
from .question_frames import Matcher
from . import zoom
from . import interaction
from .llava import capture, shrink
from .studio_io import InvalidMedia
from .temporal import residuals
from .visual_help import (ACTION, choose_tool, evidence_text, grounding_request, make_reader,
                          parse_boxes, place, read_words, referent, relative_hint)

SCORE_LAYER, CUT = 4, 16
CONTEXT = 4608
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
    valid=(4<=len(frames)<=16 and len(frames)%2==0) if video else len(frames)==1
    if not valid or any(f.size!=frames[0].size for f in frames):
        raise InvalidMedia("请使用分辨率固定的图片或视频。")
    w,h = frames[0].size
    if max(w,h)>40*min(w,h):
        raise InvalidMedia("画面过窄，请先裁剪到常规宽高比。")
    # Limit the visual length before the vision encoder sees a UHD input.
    max_area = (min(224,2240//len(frames)) if video else 1120)*28*28
    min_area = (72 if video else 384)*28*28
    opts = dict(return_tensors="pt", min_pixels=min_area, max_pixels=max_area)
    if video:
        return proc.video_processor(videos=[np.stack([np.asarray(f) for f in frames])],
                                    do_sample_frames=False, **opts)
    return proc.image_processor(images=frames, **opts)


def prompt(proc, kind, count, times, question, history, notes=""):
    """Insert the visual span once, even after dropping old turns to fit the context."""
    marker = proc.image_token if kind=="image" else proc.video_token
    code = proc.image_token_id if kind=="image" else proc.video_token_id
    history = list(history)
    while True:
        text = proc.apply_chat_template(messages(kind,question,history,times,notes),
                                        tokenize=False,add_generation_prompt=True)
        if text.count(marker)!=1:
            raise InvalidMedia("素材占位符数量异常，请新建对话。")
        expanded = text.replace(marker,marker*count,1)
        enc = proc.tokenizer(expanded,return_offsets_mapping=True,add_special_tokens=False)
        if len(enc.input_ids)<=CONTEXT:
            break
        if not history:
            if len(notes)>300:
                notes=notes[:300]
                continue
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
        self.reader = None
        self.grounder = None
        self.second = None
        self.appearance = None
        self.pose = None
        self.use_detector = detector_ready()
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
        if t!=(1 if kind=="image" else len(frames)//2) or not 1<=np.prod(grid)<=1320:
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

    def prepare(self,visual,kind,times,question,history,notes):
        ids,first,span,used=prompt(self.proc,kind,len(visual.values),times,question,history,notes)
        pos=position_ids(self.model,ids,kind,visual.thw,times,first,visual.grid).cuda()
        ids=ids.cuda()
        embeds=self.lm.embed_tokens(ids)
        embeds[0,first:first+len(visual.values)]=visual.values.to(embeds.dtype)
        return (ids,embeds,pos,first,span,visual),used

    def detail(self,image,wanted,desc,roi,memo,exhaustive,emit):
        if self.grounder is None:
            self.grounder=Grounder()
        noun=desc.noun if desc else wanted
        zone=desc.zone if desc else wanted.zone
        key=noun.phrase,zone,exhaustive
        # The detector and encoded crops can be reused when only the modifier changes.
        if memo.get("detail_key")!=key:
            emit(dict(event="stage",stage="zoom"))
            memo.pop("detail",None)
            memo.pop("detail_key",None)
            cached=memo.get("detections",{}).get((noun.phrase,False))
            pools=zoom.proposals(self.grounder,image,noun,cached[0] if cached else None,zone,exhaustive)
            memo["detail"]=(pools,{})
            memo["detail_key"]=key
        pools,features=memo["detail"]
        if desc:
            emit(dict(event="stage",stage="appearance"))
            if self.appearance is None:
                self.second=None
                torch.cuda.empty_cache()
                self.appearance=Matcher("cuda" if torch.cuda.mem_get_info()[0]>1050*2**20 else "cpu")
            return zoom.locate(image,pools,desc,self.appearance,features,roi)
        boxes=resolve(zoom.candidates(pools),[],wanted,roi)
        return zoom.trace(boxes,pools["views"],roi)

    def action_rank(self,image,desc,primary,local,roi,memo,emit):
        from .get_pose import available
        from .action_pose import Pose
        from .person import observe_one,render
        if not available() or self.appearance is None or self.grounder is None or "detail" not in memo:
            return []
        emit(dict(event="stage",stage="pose"))
        if "body" not in memo:
            if self.pose is None:
                self.second=None
                torch.cuda.empty_cache()
                if torch.cuda.mem_get_info()[0]<950*2**20:
                    return []
                self.pose=Pose()
            memo["body"]=self.pose(image)
        pools,features=memo["detail"]
        key=(memo["detail_key"],desc.phrase)
        if memo.get("action_key")!=key:
            evidence=observe_one(image,desc,memo["body"],pools,self.grounder,self.appearance,features)
            memo["action_key"],memo["action_info"]=key,evidence
        return render(primary,local,desc,memo["body"],memo["action_info"],roi,enhanced=True)

    def assist(self,tool,image,visual,question,history,roi,notes,memo,emit,exhaustive=False):
        if tool=="read":
            emit(dict(event="stage",stage="read"))
            if "words" not in memo:
                try:
                    if self.reader is None:
                        self.reader=make_reader()
                    memo["words"]=read_words(self.reader,image,roi)
                except (ImportError,OSError) as exc:
                    print("OCR unavailable:",type(exc).__name__,flush=True)
                    return [],"未安装文字识别组件，本轮由千问直接读图。"
                except (ValueError,RuntimeError) as exc:
                    print("OCR failed:",type(exc).__name__,flush=True)
                    return [],"文字识别未完成，本轮由千问直接读图。"
            rows=memo["words"]
            return rows,"" if rows else "未识别到清晰文字，可框选局部后重试。"
        if tool not in ("locate","scene"):
            return [],""
        def progress(_=None):
            emit(dict(event="stage",stage=tool))
        progress()
        wanted = object_target(question) if tool == "locate" and self.use_detector else None
        desc=description(question) if tool=="locate" and self.use_detector else None
        local=[]
        if exhaustive and not (desc or wanted) and self.use_detector:
            desc=description("框出"+question)
            wanted=object_target("框出"+question)
        def with_object(boxes):
            obj=interaction.request(desc) if desc else None
            if not obj or not boxes or self.grounder is None:
                return boxes
            cache=memo.setdefault("related",{})
            try:
                if obj.phrase not in cache:
                    if len(cache)>=10:
                        cache.pop(next(iter(cache)))
                    cache[obj.phrase]=self.grounder.detect(image,obj)
                return interaction.explain(boxes,cache[obj.phrase],desc,roi)
            except (RuntimeError,ValueError,OSError) as exc:
                print("Object association unavailable:",type(exc).__name__,flush=True)
                torch.cuda.empty_cache()
                return boxes

        def check_pair(primary,local):
            from .verify_crop import conflict,compare_pair
            scores=None
            if primary and local and not desc.activity and conflict(primary[0]["box"],local[0]["box"]):
                try:
                    emit(dict(event="stage",stage="verify"))
                    scores=compare_pair(self,image,desc,[primary[0]["box"],local[0]["box"]],roi)
                except (RuntimeError,ValueError,InvalidMedia) as exc:
                    print("Crop verification failed:",type(exc).__name__,flush=True)
                    torch.cuda.empty_cache()
            return with_object(zoom.reconcile(primary,local,scores))
        if (desc and matcher_ready()) or (exhaustive and wanted and not desc):
            try:
                boxes=self.detail(image,wanted,desc,roi,memo,exhaustive,emit)
                if boxes:
                    if desc and not (desc.zone or desc.side):
                        local=boxes
                    else:
                        return with_object(boxes),""
                if wanted and wanted.ordinal:
                    return [],"候选物体不足，无法确认这个序号。可以框选要查看的区域。"
            except (ImportError,OSError,RuntimeError,ValueError) as exc:
                print("Detailed localization unavailable:",type(exc).__name__,flush=True)
                self.appearance=None
                torch.cuda.empty_cache()
        if wanted:
            # The engine scopes this cache to the current file AND crop.
            results = memo.setdefault("detections", {})
            try:
                key = wanted.phrase, wanted.color
                if key not in results:
                    if self.grounder is None:
                        self.grounder = Grounder()
                    if len(results) >= 16:
                        results.pop(next(iter(results)))
                    tiny = self.grounder.detect(image, wanted)
                    base = []
                    if base_ready():
                        try:
                            if self.second is None:
                                torch.cuda.empty_cache()
                                if torch.cuda.mem_get_info()[0] > 1500*2**20:
                                    self.second = Grounder(model=BASE)
                            if self.second is not None:
                                base = self.second.detect(image, wanted)
                        except (ImportError,OSError,ValueError,RuntimeError) as exc:
                            print("Base unavailable, using Tiny:",type(exc).__name__,flush=True)
                            self.second=None
                            torch.cuda.empty_cache()
                    results[key] = tiny, base
                boxes = resolve(*results[key], wanted, roi)
                if local:
                    return check_pair(boxes,local),""
                if wanted.zone and not wanted.color and zoom.needs_zone(resolve(*results[key],wanted),wanted.zone):
                    tiles=memo.setdefault("zone_tiles",{})
                    view_key=(key,wanted.zone)
                    try:
                        if view_key not in tiles:
                            emit(dict(event="stage",stage="zoom"))
                            if len(tiles)>=16:
                                tiles.pop(next(iter(tiles)))
                            tiles[view_key]=zoom.proposals(self.grounder,image,wanted,results[key][0],wanted.zone)["views"]
                        boxes=zoom.zone_result(*results[key],wanted,tiles[view_key],roi)
                    except (RuntimeError,ValueError,OSError) as exc:
                        print("Using full view:",type(exc).__name__,flush=True)
                        torch.cuda.empty_cache()
                if boxes:
                    return boxes, ""
                if wanted.ordinal:
                    return [],"候选物体不足，无法确认这个序号。可以框选要查看的区域。"
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                print("Detector unavailable, using Qwen:", type(exc).__name__, flush=True)
                self.grounder = self.second = None
                torch.cuda.empty_cache()
                if local:
                    return local,""
            # Restore the original free-form locator on weak or failed detections.
        request=grounding_request(tool,question)
        if tool=="locate" and ACTION.search(question):
            name_prompt=("用户问“"+question+"”。结合画面，用户要用手操作哪个物体的哪个部件？"
                         "仅输出一个包含所属物体和部件的简短名称。")
            args,_=self.prepare(visual,"image",[0.],name_prompt,history[-2:],notes)
            name=self.answer(*args,20,False,progress)["text"].strip("。 \n")
            if 1<len(name)<=24 and "<|" not in name:
                request="请定位图中的"+name+"，输出格式为 JSON 列表，每项包含 bbox_2d 和 label。"
        independent=request.startswith("请定位图中的") or tool=="scene"
        args,_=self.prepare(visual,"image",[0.],request,[] if independent else history[-3:],
                            "" if independent else notes)
        raw=self.answer(*args,156 if tool=="scene" else 90,False,progress)
        boxes=parse_boxes(raw["text"],visual.grid,roi)
        if desc and desc.activity and not (desc.zone or desc.side or desc.clothing):
            try:
                ranked=self.action_rank(image,desc,boxes,local,roi,memo,emit)
                if ranked:
                    return ranked,""
            except (RuntimeError,ImportError,OSError,ValueError) as exc:
                print("Using full-view action result:",type(exc).__name__,flush=True)
                self.pose=None
                torch.cuda.empty_cache()
        if local:
            return check_pair(boxes,local),""
        return with_object(boxes),"" if boxes else "模型没有给出有效位置，可拖框指定区域。"

    @torch.inference_mode()
    def chat(self,kind,frames,times,question,history,limit,compare,memo,emit,
             mode="auto",roi=None,reply=None,subject=None,parent_box=None,timing_signal=None,story_mode=False):
        if kind=="video" and (self.grounder is not None or self.appearance is not None):
            self.grounder = self.second = self.appearance = self.pose = None
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cached = "visual" in memo
        t = stamp()
        model_kind,views,model_times,guide=kind,frames,times,""
        if story_mode and kind=="video" and not compare:
            from .story import prepare_views
            model_kind,views,model_times,guide=prepare_views(frames,times,question,story_mode)
        if not cached:
            memo["visual"] = self.encode(model_kind,views)
        visual = memo["visual"]
        vision_ms = (stamp()-t)*1000
        tool=choose_tool(mode,question,[reply] if reply else history) if kind=="image" else "plain"
        if tool=="zoom":
            tool="locate"
        notes=[guide] if guide else []
        if roi:
            notes.append("本轮仅看用户框选的局部，位于原图"+place(roi)+"。此前回答可能来自其他区域。")
        if reply:
            notes.append("用户明确引用了这一轮，优先用它理解本轮代词。问题为“"+
                         reply[0][:320]+"”，当时的回答为“"+reply[1][:500]+"”。")
        start=stamp()
        resolved=referent(question,subject) if not roi and tool=="locate" else question
        boxes,warning=self.assist(tool,frames[0],visual,resolved,history,roi,
                                  "\n".join(notes),memo,emit,exhaustive=mode=="zoom")
        assist_ms=(stamp()-start)*1000
        # Keep the matched comparison free of hints decoded from a full-model
        # pass. OCR and boxes are still available for visual inspection.
        relation=""
        if boxes and not compare:
            notes.append(evidence_text(boxes,question,tool))
            if resolved!=question:
                notes.append("上文指向的物体是"+subject+"。请按“"+resolved+"”理解本轮问题。")
                if parent_box and len(boxes)==1:
                    relation=relative_hint(parent_box,boxes[0],subject)
                    notes.append(relation)
            if tool=="locate" and ACTION.search(question) and len(boxes)==1:
                target=boxes[0]
                notes.append("需要操作的部件候选为"+target["text"]+"，在画面"+place(target["box"])+
                             "。请指出要触碰的部件名和它所在的画面区域，不要猜测手的起始位置或移动方向。")
        if tool=="scene":
            notes.append("先分清用户问到的对象，再按它们的位置、动作或遮挡关系组织回答，避免混淆同类物体。")
        out = dict(model=MODEL_NAME,grid=visual.grid,count=len(visual.values),
                   times=times,kind=kind,vision_ms=round(vision_ms,2),cache_hit=cached,
                   tool=tool,boxes=boxes,warning=warning,roi=roi,assist_ms=round(assist_ms,2),
                   used_hints=bool(boxes and not compare),relation=relation)
        if guide:
            out["video_guide"]=guide
        if not boxes and not compare and warning.startswith("候选物体不足"):
            emit(dict(event="text",target="full",text=warning))
            out.update(model="Grounding DINO", context=0, warning="",
                       full=dict(text=warning,source="coordinates",tokens=0,limited=False,
                                 first_ms=None,total_ms=None),
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
            return out
        if boxes and boxes[0].get("detector") and not compare:
            text = describe(boxes)
            if boxes[0].get("action"):
                if len(boxes)>1:
                    text+=" 优先看 1 号。可点选其他人，继续核对动作。"
            elif len(boxes)==2 and boxes[0].get("route"):
                text+=" 两种方法给出的框不同，优先看 1 号（"+boxes[0]["route"]+"），2 号供核对。"
            emit(dict(event="text",target="full",text=text))
            name = "Grounding DINO Tiny + Base" if any(b.get("detector","").endswith("pair") for b in boxes) else "Grounding DINO Tiny"
            if boxes[0].get("evidence"):
                name+=" + SigLIP 2"
            if any(b.get("detector")=="qwen-attribute" or "verification" in b for b in boxes):
                name+=" + 千问"
            if boxes[0].get("action"):
                name="千问 + 人体姿态与动作匹配"
            out.update(model=name, context=0,
                       full=dict(text=text,source="coordinates",tokens=0,limited=False,
                                 first_ms=None,total_ms=None),
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
            return out
        if timing_signal and kind=="video" and not compare:
            from .time_vote import (option_order,internal_question,decide,render_answer,weights,LABELS)
            signal,duration=timing_signal
            prompts=internal_question(question)
            args,used=self.prepare(visual,kind,times,prompts,history,"\n".join(notes))
            emit(dict(event="stage",stage="full"))
            probe=self.answer(*args,1,False,lambda event:None)
            order=option_order(question) or tuple("ABCD")
            vote=order.index(probe["text"]) if probe["text"] in order else None
            choice=decide(signal,vote,weights())
            text=render_answer(question,choice,duration)
            emit(dict(event="text",target="full",text=text))
            out.update(context=used,model="千问 + SigLIP 2 · 时段判断",
                       readout=dict(qwen=LABELS[vote] if vote is not None else None,
                                    selected=LABELS[choice],raw=probe["text"]),
                       full=dict(probe,text=text,source="timeline",limited=False),
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
            return out
        args,used=self.prepare(visual,model_kind,model_times,question,history,"\n".join(notes))
        out["context"]=used
        for short in ([False,True] if compare else [False]):
            key = "compact" if short else "full"
            emit(dict(event="stage",stage=key))
            out[key] = self.answer(*args,limit,short,emit)
        if story_mode=="motion" and guide:
            from .flow import camera_note
            out["warning"]=camera_note(question,guide,out["full"]["text"])
        out["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20,1)
        return out
