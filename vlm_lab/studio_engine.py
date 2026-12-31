"""Local prediction engine. Keep no more than one loaded model and one media key."""
from dataclasses import replace
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from .order_probe import END
from .results import load
from .studio_io import InvalidMedia

REFERENCE = "Describe this video."


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def ms(start):
    return round((tick()-start)*1000,3)


class FirstToken(StoppingCriteria):
    def __init__(self):
        self.when = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.when is None:
            self.when = tick()
        return False


def answer(runner, args, choices):
    if choices:
        pred, scores = runner.predict(args, choices)
        return pred, tick(), scores
    watch = FirstToken()
    out = runner.net.generate(**args, do_sample=False, max_new_tokens=20,
                              stopping_criteria=StoppingCriteriaList([watch]))
    text = runner.tok.decode(out[0,args["input_ids"].size(1):],skip_special_tokens=True).strip()
    if watch.when is None:
        raise RuntimeError("No generation step was captured")
    return text, watch.when, []


def frame_probe(runner, ids, region, v, ref, cache, reverse=False):
    suffix = "back" if reverse else "forward"
    key = "neutral_"+suffix
    if reverse:
        v = v.reshape(8,64,-1).flip(0).reshape_as(v)
    q = runner.score(ids,region,v)
    if key not in cache:
        cache[key] = runner.score(*ref,v)
    return q,cache[key]


@torch.inference_mode()
def run_video(runner, frames, times, question, choices, mode, memo):
    from .video_study import plan
    from .evidence import apply_plan
    torch.cuda.reset_peak_memory_stats()
    start = tick()
    text = question+(END if choices else "\nAnswer briefly.")
    use_bridge = mode in ("bridge","bridge_only")
    method = mode.removesuffix("_only")
    semantic = method in ("semantic","balance","peak")
    guarded = method=="guarded"
    retention = method in ("retain","reuse5","correct","motion31")
    if (retention or method=="drop176") and not choices:
        raise InvalidMedia("证据保留对照需要 2 到 4 个选项。")
    direct = mode in ("four","four_only") or semantic or guarded
    single = mode.endswith("_only")
    if (semantic or guarded) and not choices:
        raise InvalidMedia("跨帧证据融合需要 2 到 4 个选项。")
    if not direct or not single:
        ids, region = runner.prompt(text, times)
    # With temporal reconstruction, only the prompt is shared. Never access
    # the eight-frame feature tensor to compute a four-encode answer.
    prompt_ms = ms(start)
    cached = ("four" if direct else "bridge" if use_bridge else "features") in memo
    full_hit = "features" in memo and not single
    base, original_logits, full_ms, full_total = None, [], None, None
    shared = 0. if direct else prompt_ms
    if not single:
        start = tick()
        if not full_hit:
            memo["features"] = runner.encode(frames)[0]
        v = memo["features"]
        if not (use_bridge or direct):
            shared += ms(start)
        base, when, original_logits = answer(runner,runner.inputs(ids,v,list(range(512))),choices)
        full_ms = prompt_ms + (when-start)*1000
        full_total = prompt_ms + ms(start)
    start = tick()
    if retention:
        from .studio_retention import prepare
        if single:
            if not cached:
                memo["features"]=runner.encode(frames)[0]
            v=memo["features"]
        extra={}
        if method=="motion31":
            from .studio_motion import motion
            prep=ms(start)
            kept,pred,compressed_logits,extra["motion31"]=motion(runner,ids,region,v,question,choices,frames)
        elif method=="correct":
            from .studio_correctness import rescore
            prep=ms(start)
            kept,pred,compressed_logits,extra["rescore"]=rescore(runner,v,times,question,choices)
        else:
            kept,predict=prepare(runner,ids,region,v,question,method)
            prep=ms(start)
            pred,compressed_logits=predict(choices)
        elapsed=shared+ms(start)
        return dict(grid=8,model="SmolVLM2-256M",original=base,compressed=pred,full_count=512,
                    kept=kept,swaps=[],links=[],fused=0,full_ms=None if single else round(full_ms,2),
                    compact_ms=round(elapsed,2),full_total_ms=None if single else round(full_total,2),
                    compact_total_ms=round(elapsed,2),shared_ms=shared,prep_ms=prep,cache_hit=cached,
                    temporal_scales=[],scores=[original_logits,compressed_logits],
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),compressed_only=single,
                    retention=dict(depth=5,regions=len({(k//64,k%64//16,k%8//2) for k in kept})),**extra)
    if use_bridge:
        from .bridge import encode
        if not cached:
            memo["bridge"] = encode(runner, frames, times)
        v, spec = memo["bridge"]
    if direct:
        from .bridge import layout, preview, encode_four
        from .four_live import select, padded_choices, on_timeline
        if not cached:
            spec = layout(preview(frames),times)
            memo["four"] = encode_four(runner,frames,spec),spec
        v,spec = memo["four"]
        ids,region = runner.prompt(text,[times[i] for i in spec.anchors])
        chosen,padded = select(runner,ids,region,v)
    elif mode in ("quick","drop176") or use_bridge:
        from .local_probe import choose
        chosen = choose(v, runner.score(ids, region, v))
    else:
        neutral = runner.prompt(REFERENCE,times)
        forward = frame_probe(runner,ids,region,v,neutral,memo)
        reverse = frame_probe(runner,ids,region,v,neutral,memo,True) if mode in ("dual","project") else None
        chosen = plan("dual" if mode=="project" else mode,v,forward,reverse)
    scales=[]
    if mode=="drop176":
        compressed=v[chosen.kept]
        chosen.links=[]
    elif mode in ("project","quick") or use_bridge:
        from .temporal import mix
        compressed,scales=mix(v,chosen,"project",diagnostic=True)
    else:
        compressed = apply_plan(v,chosen)
    short = runner.inputs(ids,compressed,chosen.kept)
    prep = ms(start)
    if direct and choices and padded and short["input_ids"].shape[1]<=336:
        pred,compressed_logits = padded_choices(runner,short,choices)
        when = tick()
    else:
        pred, when, compressed_logits = answer(runner,short,choices)
    if semantic:
        from .semantic import observe, compare
        from .semantic_encoder import Encoder
        owner = getattr(runner,"original",runner)
        cold = getattr(owner,"semantic_encoder",None) is None
        if cold:
            owner.semantic_encoder = Encoder()
        model = owner.semantic_encoder
        hit = "semantic_images" in memo
        if not hit:
            memo["semantic_images"] = model.images(frames)
        stem,*options = question.splitlines()
        options = [s[3:].strip() for s in options]
        evidence = observe(model,memo["semantic_images"],stem,options)
        evidence_scores,detail = compare(evidence,times,spec.anchors,compressed_logits)
        fused = evidence_scores["best" if method=="peak" else "fused"]
        mean = evidence_scores["mean8"]
        label = lambda s: choices[max(range(len(s)),key=s.__getitem__)]
        verification = dict(detail,base=pred,base_scores=compressed_logits,average=label(mean),
                            method=method,peak=label(evidence_scores["best"]),
                            mean_scores=mean,cache_hit=hit,loaded=cold)
        if method=="balance":
            from .balance import read_cycle, combine, use_text
            cycle,rotations = read_cycle(runner,v,[times[i] for i in spec.anchors],
                                         stem,options,compressed_logits)
            enabled = use_text(options)
            out,idx,_ = combine(cycle,rotations,evidence,times,spec.anchors,enabled)
            verification.update(cycle=cycle,rotations=rotations,enabled=enabled,
                                aligned=out["balanced"])
            compressed_logits,pred = out["final"],choices[idx]
        else:
            compressed_logits,pred = fused,label(fused)
        marks = np.asarray(evidence["matches"])
        if evidence["pair"]:
            marks = (marks[:,::2]+marks[:,1::2])/2
        verification["peaks"] = marks.argmax(0).tolist()
        when = tick()
    if guarded:
        from .change_gate import decide, route, visual
        stem,*options = question.splitlines()
        options = [o[3:].strip() for o in options]
        rule = route(stem,options)
        evidence = None
        hit,cold = False,False
        if rule["path"]=="visual":
            from .semantic_encoder import Encoder
            owner = getattr(runner,"original",runner)
            cold = getattr(owner,"semantic_encoder",None) is None
            if cold:
                owner.semantic_encoder = Encoder()
            model = owner.semantic_encoder
            hit = "match_four" in memo
            if not hit:
                memo["match_four"] = model.images([frames[i] for i in spec.anchors])
            evidence = visual(model,memo["match_four"],options)
        elif rule["path"] in ("device","light"):
            from .change_track import track
            hit = "motion_region" in memo
            if not hit:
                memo["motion_region"] = track(frames)
            evidence = memo["motion_region"]
        decision = decide(rule,compressed_logits,evidence)
        verification = dict(decision,route=rule["path"],base=pred,base_scores=compressed_logits,
                            candidate=choices[int(np.argmax(decision["proposal"]))],
                            aspect=[f.width/f.height for f in frames],
                            signal=evidence if isinstance(evidence,dict) else None,
                            cache_hit=hit,loaded=cold)
        compressed_logits = decision["final"]
        pred = choices[int(np.argmax(compressed_logits))]
        when = tick()
    compact_ms = shared + (when-start)*1000
    total = shared + ms(start)
    if direct:
        chosen = on_timeline(chosen,spec.anchors)
    result = dict(grid=8, model="SmolVLM2-256M", original=base, compressed=pred, full_count=512,
                kept=chosen.kept, swaps=chosen.swaps, links=chosen.links, fused=len(chosen.links),
                full_ms=None if single else round(full_ms,2), compact_ms=round(compact_ms,2),
                full_total_ms=None if single else round(full_total,2), compact_total_ms=round(total,2),
                shared_ms=shared, prep_ms=prep, cache_hit=cached,temporal_scales=scales,
                scores=[original_logits,compressed_logits], peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
    if use_bridge:
        result.update(bridge=spec.metadata(), full_cache_hit=full_hit, compressed_only=single)
    if direct:
        result.update(four=dict(anchors=list(spec.anchors)),full_cache_hit=full_hit,compressed_only=single)
    if semantic:
        result.update(semantic=verification,model="SmolVLM2-256M + SigLIP 2 Base")
    if guarded:
        result.update(guarded=verification)
        if rule["path"]=="visual":
            result.update(model="SmolVLM2-256M + SigLIP 2 Base")
    return result


@torch.inference_mode()
def run_image(runner, im, question, mode, memo):
    from .image_transfer import ImageGuide, REFERENCE as IMAGE_REFERENCE
    from .policy import Policy
    design = load(Path("examples/gqa/design.json"))
    cfg = Policy(**design["config"])
    ref = runner.run(im,question,"full",limit=12)
    cold_cost = 0.
    cached = False
    guide = None
    ref_peak = 0.
    if mode in ("contrast","guard","content","pool","local"):
        cached = "neutral" in memo
        if not cached:
            start = tick()
            memo["neutral"] = runner.run(im,IMAGE_REFERENCE,"adaptive",replace(cfg,prior=0.),
                                          score_only=True).numpy()
            cold_cost = ms(start)
            ref_peak = torch.cuda.max_memory_allocated()/2**20
        if mode in ("pool","local"):
            from .fusion import FusionGuide
            weights=load(Path("examples/detail/head.json"))["weights"]
            guide=FusionGuide(memo["neutral"],runner,mode,weights=weights)
        elif mode=="guard":
            from .detail import LiveGuide
            weights=load(Path("examples/detail/head.json"))["weights"]
            guide=LiveGuide(memo["neutral"],runner,weights)
        elif mode=="content":
            from .detail import DetailGuide
            from .detail_head import visible_area
            guide=DetailGuide(memo["neutral"],visible_area(im.size),"content")
        else:
            guide = ImageGuide(memo["neutral"], "joint")
    runner.collect=mode in ("guard","pool","local")
    try:
        if mode in ("late","late_drop"):
            from .delayed import delayed
            compact = delayed(runner,im,question,cfg,fuse=mode=="late",limit=12,diagnostic=True)
        else:
            compact = runner.run(im,question,"adaptive" if guide else mode,cfg,design["budget"],
                                 guide=guide,limit=12)
    finally:
        runner.collect=False
        runner.maps=None
    return dict(grid=24, model="LLaVA-1.5-7B · NF4",original=ref["prediction"],
                compressed=compact["prediction"],full_count=576,kept=compact["kept"],
                reserved=guide.reserved if mode in ("guard","pool","local") else [],
                cosines=guide.cosines if mode in ("pool","local") else [],
                cls=int(mode=="zip"),swaps=compact.get("swaps",[]),links=compact.get("links",[]),
                fused=None if mode=="zip" else compact["fused"],
                full_ms=ref["ttft"], compact_ms=round(compact["ttft"]+cold_cost,2),
                full_total_ms=ref["elapsed"], compact_total_ms=round(compact["elapsed"]+cold_cost,2),
                neutral_ms=cold_cost,cache_hit=cached,peak_mib=round(max(ref_peak,compact["mib"],ref["mib"]),1))


def verified_video():
    from .download import checksum
    from .get_video import MODEL
    from .replay_runner import compatible
    if not compatible():
        return False
    files=json.loads(Path(__file__).with_name("video_files.json").read_bytes())["files"]
    return all((MODEL/Path(k).name).is_file() and checksum(MODEL/Path(k).name)==v
               for k,v in files.items())


class Engine:
    def __init__(self):
        self.runner = None
        self.fast = None
        self.image_replay = None
        self.active = None
        self.memo = {}
        self.last = None

    def clear(self, unload=False):
        self.memo.clear()
        self.last = None
        if unload:
            self.image_replay = None
            if self.fast is not None:
                self.fast.close()
                self.fast = None
            self.runner = None
            self.active = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def switch(self, kind):
        if kind == self.active:
            return False
        self.clear(unload=True)
        if not torch.cuda.is_available():
            raise InvalidMedia("未检测到可用的 CUDA 显卡，请检查本机 PyTorch 环境。")
        if kind == "chat":
            from .qwen_chat import QwenChat
            self.runner = QwenChat()
        elif kind == "image":
            from .fusion import FusionRunner
            self.runner = FusionRunner()
        elif kind == "video":
            from .media import VideoRunner
            self.runner = VideoRunner()
        else:
            raise InvalidMedia("未知的模型类型。")
        self.active = kind
        return True

    def chat(self, kind, frames, times, media_key, turn, emit):
        key = ("chat",kind,media_key)
        if self.active!="chat":
            raise RuntimeError("Chat model not loaded")
        if self.last!=key:
            self.clear()
        self.last = key
        try:
            return self.runner.chat(kind,frames,times,memo=self.memo,emit=emit,**turn)
        except Exception:
            self.clear()
            raise

    def predict(self, kind, frames, times, question, choices, mode, media_key, reuse=True, replay=False):
        loaded = self.switch(kind)
        requested = replay and kind=="video"
        reason = ""
        if requested and not choices:
            reason = "开放问答沿用原始生成流程"
        elif requested and self.fast is None:
            from .replay_runner import ReplayRunner
            if verified_video():
                self.fast = ReplayRunner(self.runner)
            else:
                reason = "当前环境或模型未通过重放配置检查"
        fast = self.fast if requested and not reason else None
        key = (kind,media_key,fast is not None)
        if not reuse or self.last != key:
            self.clear()
        memo = self.memo if reuse else {}
        self.last = key if reuse else None
        try:
            if kind=="video":
                if fast is not None:
                    fast.fallbacks.clear()
                    before=fast.build_ms
                    try:
                        result=run_video(fast,frames,times,question,choices,mode,memo)
                    except RuntimeError:
                        # Discard all partial graph results before the eager retry.
                        self.clear()
                        fast.close()
                        self.fast=fast=None
                        reason="图执行失败，已重新用原流程计算"
                if fast is None:
                    result=run_video(self.runner,frames,times,question,choices,mode,memo)
                if requested:
                    result["replay"]=dict(active=fast is not None,reason=reason,
                                          graphs=len(fast.graphs) if fast else 0,
                                          build_ms=round(fast.build_ms-before,2) if fast else 0,
                                          fallback=list(fast.fallbacks) if fast else [])
            else:
                result = run_image(self.runner,frames[0],question,mode,memo)
        except Exception:
            self.clear()
            raise
        result["count"] = len(result["kept"])+result.get("cls",0)
        if result.get("links"):
            from .evidence import Settings
            result["mix"] = Settings().mix
        result.update(loaded=loaded,mode=mode,kind=kind,choices=choices,times=times)
        return result
