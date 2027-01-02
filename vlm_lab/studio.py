"""Local-only inference studio. Start at the repository root with --open."""
import argparse
import base64
import hashlib
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import secrets
import socket
import threading
import time
from urllib.parse import unquote
import webbrowser

from PIL import ImageOps

from .studio_io import LIMITS, MODES, SAMPLES, InvalidMedia, decode, decode_video, sample, validate
from .chat_io import MAX_METADATA, unpack
from .visual_help import crop_image
from .get_qwen import available as chat_ready
from .get_siglip import available as match_ready

from .revision import REVISION

VERSION = "vlm-token-lab-r36-"+REVISION


def contrast_frames(frames,action):
    if len(frames)!=8:
        raise InvalidMedia("反事实配对仅适用于八帧视频。")
    if action=="move":
        return frames[::-1]
    if action=="side":
        return [ImageOps.mirror(im) for im in frames]
    raise InvalidMedia("未知的配对方式。")


def preview(image,kind):
    buf = BytesIO()
    if kind == "video":
        view = ImageOps.pad(image,(512,512),color=(128,128,128))
    else:
        edge = max(image.size)
        view = ImageOps.expand(image, ((edge-image.width)//2,(edge-image.height)//2,
                                     (edge-image.width+1)//2,(edge-image.height+1)//2), (122,116,104))
        view.thumbnail((768,768))
    view.save(buf,"JPEG",quality=89)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Studio:
    def __init__(self, engine=None):
        from .library_http import Library
        self.library = Library(self)
        self.engine = engine
        self.decoded = None
        self.adaptive = None
        self.matcher = None
        self.bank = None
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.stage = "idle"
        self.active_turn = None
        self.observer=self.last_track=None

    def clear(self):
        self.observer=self.last_track=None
        self.decoded = None
        self.adaptive = None
        self.matcher = self.bank = None
        self.library.reranker.memo.clear()
        self.library.queries.clear()
        self.library.expire_reply()
        if self.engine is not None:
            self.engine.clear(unload=True)

    def home(self):
        available = {k:Path(v[0]).is_file() for k,v in SAMPLES.items()}
        page = Path(__file__).with_name("studio.html").read_text(encoding="utf8")
        page = page.replace("/*CHAT_CSS*/",Path(__file__).with_name("chat.css").read_text(encoding="utf8"))
        page = page.replace("/*CHAT_JS*/",Path(__file__).with_name("chat.js").read_text(encoding="utf8"))
        page = page.replace("__LAB_TOKEN__",self.token).replace("/*SAMPLES*/null",json.dumps(available))
        page=page.replace("__LAB_REVISION__",REVISION[:7])
        page=page.replace("/*ADAPTIVE*/false","true")
        page=page.replace("/*MATCH_READY*/false",json.dumps(match_ready()))
        return page.replace("/*CHAT_READY*/false",json.dumps(chat_ready())).encode()

    def evidence(self,data,kind,question,compare,replay=False):
        from .studio_io import decode_image
        q=question.strip()
        if kind!="image" or not 1<=len(q)<=300 or not q.isascii() or not q.isprintable() or not any(c.isalpha() for c in q) or "<" in q:
            raise InvalidMedia("请选择静态图片，并输入一行英文是非题，最多 300 个字符。")
        frame=decode_image(data)
        from .r34_live import predict
        if self.engine is None:
            from .studio_engine import Engine
            self.engine=Engine()
        self.stage="load"
        self.engine.switch("chat")
        self.stage="predict"
        return dict(predict(self.engine,frame,q,compare,replay),revision=REVISION)

    def question_video(self, data, digest, turn, emit, mode="question"):
        from .question_frames import Bank, Matcher, phrase, movement
        if not match_ready():
            raise InvalidMedia("请运行 python -m vlm_lab.get_siglip，或选择其他抽帧方式。")
        emit(dict(event="stage",stage="match"))
        reused = self.bank is not None and self.bank[0] == digest
        if not reused:
            self.bank = None
            images, timeline, meta = decode_video(data, sampling="pool")
            if self.matcher is None:
                import torch
                torch.set_num_threads(min(torch.get_num_threads(), 6))
                self.matcher = Matcher("cuda" if torch.cuda.mem_get_info()[0]>1100*2**20 else "cpu")
            bank = Bank(meta["indices"], self.matcher.images(images), movement(images))
            self.bank = digest, images, timeline, meta, bank, {}
        _, images, timeline, meta, bank, _ = self.bank
        query = turn["question"]
        prior = turn.get("reply") or (turn.get("history") or [None])[-1]
        if prior and query.startswith(("它","他","她","这个","那","然后","刚才","接着")):
            query = prior[0][:100]+" "+query
        detail={}
        if mode=="timeline":
            from .timeline import timeline as choose_timeline
            from .time_vote import asks_interval,temporal_inputs
            text=self.matcher.texts([phrase(query)])[0]
            curve=bank.vectors @ text
            info=choose_timeline(curve,bank.motion,timeline)
            picks,reasons=info["picks"],info["reasons"]
            signal=temporal_inputs(curve,bank.motion,timeline)
            readout=bool(signal and asks_interval(turn["question"]) and not turn.get("compare"))
            detail=dict(timing=info,cue=readout)
            if readout:
                turn["timing_signal"]=(signal,info["duration"])
        else:
            picks, reasons = self.matcher.choose(bank, query)
        indices = [bank.indices[i] for i in picks]
        analysis = dict(meta, mode=mode, indices=indices, reasons=reasons,
                        candidates=len(images), query=phrase(query), bank_hit=reused,**detail)
        media_key = (mode, digest, tuple(indices))
        return [images[i] for i in picks], [timeline[i] for i in picks], analysis, media_key

    def chat(self, data, kind, turn, emit):
        self.stage = "decode"
        emit(dict(event="stage",stage=self.stage))
        digest = hashlib.sha256(data).hexdigest()
        start=time.perf_counter()
        analysis=None
        turn=turn.copy()
        match_images=None
        if kind=="video" and turn.get("sampling") in ("question","search","timeline"):
            sampling=turn.pop("sampling")
            self.decoded=None
            frame_mode="timeline" if sampling=="timeline" else "question"
            frames,times,analysis,selection_key=self.question_video(data,digest,turn,emit,frame_mode)
            if sampling=="search":
                # Retain the exact same QA input as fixed8, including for VFR clips.
                # Matched previews are only for the user's seek bar.
                match_images=frames
                matches=dict(analysis,times=times)
                memo=self.bank[-1]
                if "uniform" not in memo:
                    memo["uniform"]=decode_video(data,sampling="fixed8")
                frames,times,uniform=memo["uniform"]
                analysis=dict(uniform,mode="search",matches=matches)
                digest=("search",digest)
            else:
                digest=selection_key
            hit=bool(self.adaptive and self.adaptive[0]==digest)
            self.adaptive=digest,frames,times,analysis
        elif kind=="video":
            self.bank=None
            self.decoded = None
            selection = turn.pop("sampling", "adaptive")
            digest = (selection, digest)
            hit=bool(self.adaptive and self.adaptive[0]==digest)
            if not hit:
                self.adaptive=None
                def progress(n):
                    emit(dict(event="stage",stage="scan",frames=n))
                mode="adaptive" if selection=="story" else selection
                frames,times,analysis=decode_video(data,sampling=mode,progress=progress)
                self.adaptive=digest,frames,times,analysis
            _,frames,times,analysis=self.adaptive
            if selection=="story":
                from .story import pick,policy
                method="base" if turn["compare"] else policy(turn["question"])
                analysis=dict(analysis,mode="story",story=method=="strip",method=method)
                if method!="base":
                    turn["story_mode"]=method
                if method=="strip":
                    subset=pick(times)
                    for key in ("indices","reasons","changes"):
                        if key in analysis:
                            analysis[key]=[analysis[key][i] for i in subset]
                    frames=[frames[i] for i in subset]
                    times=[times[i] for i in subset]
                    digest=("sheet",digest)
        else:
            self.bank=self.matcher=None
            self.adaptive=self.decoded=None
            frames,times = decode(kind,data)
            original=frames[0].size
            frames[0],turn["roi"]=crop_image(frames[0],turn.get("roi"))
            digest=(digest,tuple(turn["roi"] or []))
        decode_ms=(time.perf_counter()-start)*1000
        if kind=="video" and turn.get("story_mode")=="motion" and not turn.get("compare") and not turn.get("reply"):
            from .movement import resolve
            mark=time.perf_counter()
            def observe(name):
                from .get_grounding import available
                if not available() or min(frames[0].size)<48:
                    return []
                key=(digest,name.phrase)
                if self.last_track and self.last_track[0]==key:
                    return self.last_track[1]
                emit(dict(event="stage",stage="locate"))
                from .subject_track import Observer
                if self.observer is None:
                    self.observer=Observer()
                sequence=self.observer.read(frames,name)
                self.last_track=(key,sequence)
                return sequence
            evidence=resolve(frames,turn["question"],observe)
            if evidence:
                duration=round((time.perf_counter()-mark)*1000,2)
                title={"target":"目标轨迹","object":"目标跟踪 · Grounding DINO"}.get(evidence["key"],"运动方向 · 光流估计")
                result=dict(model=title,count=0,times=times,kind=kind,tool="motion",boxes=[],warning="",
                            assist_ms=duration,context=0,decode_ms=round(decode_ms,2),trajectory=evidence,
                            sampling=analysis,sample_hit=hit,thumbs=[chat_preview(f,168) for f in frames],
                            full=dict(text=evidence["text"],source="trajectory",tokens=0,limited=False,
                                      first_ms=None,total_ms=None))
                emit(dict(event="text",target="full",text=evidence["text"]))
                emit(dict(event="done",result=result))
                return
        self.stage = "load"
        emit(dict(event="stage",stage=self.stage))
        if self.engine is None:
            from .studio_engine import Engine
            self.engine = Engine()
        loaded = self.engine.switch("chat")
        self.stage = "predict"
        emit(dict(event="stage",stage="encode"))
        result = self.engine.chat(kind,frames,times,digest,turn,emit)
        result["loaded"] = loaded
        result["decode_ms"]=round(decode_ms,2)
        if analysis:
            result["sampling"]=analysis
            result["sample_hit"]=hit
            result["thumbs"]=[chat_preview(f,168) for f in frames]
            if match_images:
                result["match_thumbs"]=[chat_preview(f,168) for f in match_images]
        else:
            result["original_size"]=original
        if turn["compare"]:
            result["photos"] = [chat_preview(f) for f in frames]
        emit(dict(event="done",result=result))

    def predict(self, data, kind, mode, question, reuse, replay=False,contrast=""):
        self.bank=self.matcher=None
        self.adaptive=None
        text,choices = validate(kind,mode,question)
        if contrast and (kind!="video" or choices!="ABC" or contrast not in ("move","side")
                         or mode.removesuffix("_only") not in ("correct","retain","drop176","motion31")):
            raise InvalidMedia("配对演示请使用视频三选一和支持的压缩方法。")
        self.stage = "decode"
        digest = hashlib.sha256(data).hexdigest()
        hit = bool(reuse and kind == "video" and self.decoded and self.decoded[0] == digest)
        if hit:
            _,frames,times,photos = self.decoded
            decode_ms = 0.
        else:
            self.decoded = None
            start = time.perf_counter()
            frames,times = decode(kind,data)
            decode_ms = (time.perf_counter()-start)*1000
        self.stage = "load"
        if self.engine is None:
            from .studio_engine import Engine
            self.engine = Engine()
        loaded = self.engine.switch(kind)
        self.stage = "predict"
        extra = {"replay":True} if replay and kind=="video" else {}
        if contrast:
            clock=list(range(8))
            result=self.engine.predict(kind,frames,clock,text,choices,mode,digest,False,**extra)
            changed=contrast_frames(frames,contrast)
            alt=self.engine.predict(kind,changed,clock,text,choices,mode,digest+contrast,False,**extra)
            result["contrast"]=dict(action=contrast,original=alt["original"],compressed=alt["compressed"],
                                    scores=alt["scores"],kept=alt["kept"],clock=clock,
                                    changed=alt["compressed"]!=result["compressed"])
            result["contrast_photos"]=[chat_preview(changed[j],196) for j in (0,-1)]
            result["times"]=times
        else:
            clock=list(range(8)) if mode.removesuffix("_only")=="motion31" else times
            result = self.engine.predict(kind,frames,clock,text,choices,mode,digest,reuse,**extra)
            if mode.removesuffix("_only")=="motion31":
                result["times"]=times
        self.stage = "render"
        if not hit:
            photos = [preview(f,kind) for f in frames]
            # Bound the eight decoded RGB frames to roughly 64 MiB of RAM.
            if reuse and kind == "video" and sum(f.width*f.height for f in frames) <= 16_800_000:
                self.decoded = digest, frames, times, photos
        result.update(loaded=loaded, decode_ms=round(decode_ms,2), decode_hit=hit,
                      question=text, photos=photos,revision=REVISION)
        return result


def chat_preview(image,edge=680):
    # Qwen resizes with the aspect ratio retained, without square padding.
    view = image.copy()
    view.thumbnail((edge,edge))
    buf = BytesIO()
    view.save(buf,"JPEG",quality=86)
    return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def server(port=8766, app=None):
    app = app or Studio()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(60)

        def log_message(self, *args):
            pass

        def respond(self, status, payload, kind="application/json; charset=utf-8"):
            if not isinstance(payload,bytes):
                payload = json.dumps(payload,ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(payload)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                             "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                             "media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def allowed(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.allowed():
                return self.respond(403,{})
            if self.path in ("/library","/library.js","/library.css") or self.path.startswith("/local-media/"):
                return app.library.get(self)
            if self.path=="/":
                return self.respond(200,app.home(),"text/html; charset=utf-8")
            if self.path=="/r33":
                from .r33_report import render
                return self.respond(200,render(token=app.token).encode('utf8'),"text/html; charset=utf-8")
            if self.path=="/r34":
                from .r34_report import render
                return self.respond(200,render(token=app.token).encode('utf8'),"text/html; charset=utf-8")
            if self.path=="/r35":
                from .r35_report import render
                return self.respond(200,render().encode('utf8'),"text/html; charset=utf-8")
            if self.path=="/r36":
                from .r36_report import render
                return self.respond(200,render().encode('utf8'),"text/html; charset=utf-8")
            if self.path=="/version":
                return self.respond(200,{"studio":VERSION})
            if self.headers.get("X-Lab") != app.token:
                return self.respond(403,{})
            if self.path=="/progress":
                return self.respond(200,dict(stage=app.stage))
            for key,mime in (("image","image/jpeg"),("video","video/mp4"),("people","image/jpeg"),("leaves","video/mp4"),("motion","video/mp4")):
                if self.path=="/sample/"+key:
                    try:
                        return self.respond(200,sample(key),mime)
                    except (OSError,KeyError):
                        return self.respond(404,{"error":"未找到本地示例，请上传自己的文件。"})
            return self.respond(404,{})

        def send_chat(self, data, kind, turn):
            turn_id = secrets.token_urlsafe(18)
            cancelled = threading.Event()
            app.active_turn = (turn_id,cancelled)
            self.send_response(200)
            self.send_header("Content-Type","application/x-ndjson; charset=utf-8")
            self.send_header("X-Turn",turn_id)
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Connection","close")
            self.end_headers()
            self.close_connection = True

            def write(payload):
                self.wfile.write((json.dumps(payload,ensure_ascii=False,allow_nan=False)+"\n").encode())
                self.wfile.flush()

            def emit(payload):
                if cancelled.is_set():
                    raise InterruptedError
                write(payload)

            try:
                app.chat(data,kind,turn,emit)
            except InterruptedError:
                write(dict(event="stopped"))
            except (ConnectionError,TimeoutError):
                # A closed tab can also break an active stream.
                return
            except InvalidMedia as e:
                write(dict(event="error",error=str(e)))
            except Exception as e:
                print("Chat:",type(e).__name__,flush=True)
                app.clear()
                if "out of memory" in str(e).lower():
                    message = "显存不足。请先释放其他实验台的显存，再重试。"
                elif isinstance(e,(OSError,ImportError)):
                    message = "无法读取千问模型。请检查安装和权重文件。"
                else:
                    message = "本次回答失败，请重新提问或检查启动窗口。"
                write(dict(event="error",error=message))

        def reject_upload(self, status, message):
            # Closing with unread request bytes can reset a Windows connection
            # before the caller sees the error. Send first, then discard at
            # most 64 KiB for 100 ms. Never parse a rejected upload.
            self.close_connection = True
            self.respond(status, {"error": message})
            try:
                self.connection.shutdown(socket.SHUT_WR)
                deadline = time.monotonic() + .1
                remaining = min(int(self.headers.get("Content-Length", "0")), 65536)
                while remaining > 0 and (delay := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(delay)
                    block = self.rfile.read1(remaining)
                    if not block:
                        break
                    remaining -= len(block)
            except (OSError, ValueError):
                pass

        def do_POST(self):
            if (not self.allowed() or self.headers.get("X-Lab")!=app.token or
                    self.headers.get("Origin")!="http://"+self.headers.get("Host","")):
                return self.reject_upload(403, "页面已失效，请刷新。")
            if self.path=="/library":
                return app.library.post(self)
            if self.path=="/stop":
                active = app.active_turn
                matched = bool(active and self.headers.get("X-Turn")==active[0])
                if matched:
                    active[1].set()
                return self.respond(200,{"stopping":matched})
            if not app.lock.acquire(blocking=False):
                return self.reject_upload(409, "上一条推理仍在进行，请稍后再试。")
            try:
                if self.path=="/shutdown":
                    app.clear()
                    self.respond(200,{"ok":True})
                    self.server.shutdown()
                    return
                if self.path=="/clear":
                    app.clear()
                    return self.respond(200,{"ok":True})
                if self.path not in ("/predict","/chat","/evidence"):
                    return self.respond(404,{})
                kind = self.headers.get("X-Kind","")
                if kind not in MODES:
                    raise InvalidMedia("请选择图片或视频。")
                try:
                    size = int(self.headers.get("Content-Length","0"))
                except ValueError:
                    size=0
                if not 0 < size <= LIMITS[kind]+(MAX_METADATA if self.path=="/chat" else 0):
                    return self.reject_upload(413, "文件为空或超出大小限制。")
                data = self.rfile.read(size)
                if len(data)!=size:
                    raise InvalidMedia("文件接收不完整。")
                if self.path=="/chat":
                    try:
                        meta_size = int(self.headers.get("X-Text-Bytes","0"))
                    except ValueError:
                        raise InvalidMedia("无法读取对话长度。") from None
                    media, turn = unpack(data,meta_size,kind)
                    return self.send_chat(media,kind,turn)
                question = unquote(self.headers.get("X-Question",""))
                if self.path=="/evidence":
                    return self.respond(200,app.evidence(data,kind,question,self.headers.get("X-Compare")=="1",
                                                         self.headers.get("X-Replay")=="1"))
                contrast=self.headers.get("X-Contrast","")
                out = app.predict(data,kind,self.headers.get("X-Mode",""),question,
                                  self.headers.get("X-Reuse")=="1",self.headers.get("X-Replay")=="1",
                                  **({"contrast":contrast} if contrast else {}))
                return self.respond(200,out)
            except InvalidMedia as e:
                return self.respond(400,{"error":str(e)})
            except (ConnectionError,TimeoutError):
                return
            except (OSError,ImportError) as e:
                print("Local resources:",type(e).__name__,flush=True)
                return self.respond(503,{"error":"无法读取模型或本机依赖，请检查模型目录及启动窗口。"})
            except Exception as e:
                print("Inference:",type(e).__name__,flush=True)
                app.clear()
                reason = ("显存不足，请关闭其他占用显卡的程序再试。" if "out of memory" in str(e).lower()
                          else "本次推理失败。请检查模型环境或改用较短的提问。")
                return self.respond(500,{"error":reason})
            finally:
                app.active_turn = None
                app.stage = "idle"
                app.lock.release()

    return ThreadingHTTPServer(("127.0.0.1",port), Handler)


def running(port):
    conn = HTTPConnection("127.0.0.1",port,timeout=1)
    try:
        conn.request("GET","/version")
        response = conn.getresponse()
        return response.status==200 and json.loads(response.read(128))=={"studio":VERSION}
    except (HTTPException,OSError,ValueError):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8766,help="0 selects an available loopback port")
    parser.add_argument("--open",action="store_true",help="Open the studio in your default browser")
    parser.add_argument("--check",action="store_true",help="Check the local installation without loading weights")
    parser.add_argument("--library", action="store_true", help="Open the local media search page")
    args=parser.parse_args()
    route = "library" if args.library else ""
    if args.check:
        import av
        import torch
        from .studio_engine import Engine
        files = [Path("examples/gqa/design.json"), Path("examples/detail/head.json"),
                 Path("models/video/model.safetensors"),
                 Path("models/video/tokenizer.json"), Path("models/llava/tokenizer.json"),
                 Path("models/llava/model.safetensors.index.json")]
        index = files[-1]
        if index.is_file():
            names = json.loads(index.read_text(encoding="utf8"))["weight_map"].values()
            files.extend(index.parent / name for name in sorted(set(names)))
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise SystemExit("Missing files: " + ", ".join(missing))
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable")
        print(f"OK | {torch.cuda.get_device_name()} | PyTorch {torch.__version__} | PyAV {av.__version__}")
        print("Qwen chat:","ready" if chat_ready() else "optional model missing")
        return
    ports = [8766,8767,8768,8769,8770,8771,8772] if args.open and args.port==8766 else [args.port]
    if args.open:
        for port in ports:
            if port and running(port):
                webbrowser.open(f"http://127.0.0.1:{port}/{route}")
                return
    for port in ports:
        try:
            host=server(port)
            break
        except OSError:
            if args.open and running(port):
                webbrowser.open(f"http://127.0.0.1:{port}/{route}")
                return
    else:
        print("Port unavailable. If an instance is open, use it or run with --port 0.")
        raise SystemExit(1)
    with host:
        url = f"http://127.0.0.1:{host.server_port}/{route}"
        print("VLM Token Lab  |  Ctrl+C to stop\n"+url,flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            host.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=="__main__":
    main()
