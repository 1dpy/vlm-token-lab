"""Loopback-only library controller and signed seekable media responses."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import json
from pathlib import Path
import os
import re
import subprocess
import sys
import threading
import time

from .get_siglip import available
from .get_library_speech import ready as speech_ready
from . import library_captions as captions, library_photos as photos
from .library_text_search import search as search_words
from .library_rerank import Reranker, METHODS
from .library_match import verify
from . import library_memory as memory, library_soft as soft
from .library import (Cancelled, EXAMPLES, Index, InvalidMedia, VIDEOS, check,
                      jpeg, photo, query_text)


def select_files(kind, stop):
    proc = subprocess.Popen([sys.executable, "-m", "vlm_lab.library_picker", kind],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    with proc:
        while True:
            try:
                data,_ = proc.communicate(timeout=.25)
                break
            except subprocess.TimeoutExpired:
                if stop.is_set():
                    proc.terminate()
                    raise Cancelled
        if proc.returncode:
            raise InvalidMedia("无法打开文件选择器，请用带 Tk 的本机 Python 启动实验台。")
        return [Path(p) for p in json.loads(data)]


def byte_range(value, size):
    if not value:
        return 0, size-1
    match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", value.strip())
    if not match or not any(match.groups()):
        raise ValueError
    a,b = match.groups()
    lo = int(a) if a else max(0, size-int(b))
    hi = min(size-1, int(b)) if b and a else size-1
    if lo > hi:
        raise ValueError
    return lo, hi


def stream(handler, path, size):
    request = handler.headers.get("Range")
    try:
        lo, hi = byte_range(request,size)
    except ValueError:
        handler.send_response(416)
        handler.send_header("Content-Range", f"bytes */{size}")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return
    with path.open("rb") as f:
        f.seek(lo)
        handler.send_response(206 if request else 200)
        handler.send_header("Content-Type", VIDEOS[path.suffix.lower()])
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Cache-Control", "private, no-store")
        handler.send_header("Cross-Origin-Resource-Policy","same-origin")
        handler.send_header("X-Content-Type-Options","nosniff")
        if request:
            handler.send_header("Content-Range",f"bytes {lo}-{hi}/{size}")
        left = hi-lo+1
        handler.send_header("Content-Length", str(left))
        handler.end_headers()
        try:
            while left:
                chunk = f.read(min(256*1024,left))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                left -= len(chunk)
        except (OSError, TimeoutError):
            return  # Browsers close a stream on seek or when the viewer closes.


def example_sources():
    folder, film = EXAMPLES/"相册示例", EXAMPLES/"世界片段.mp4"
    sample = EXAMPLES/"拾景对白练习.mp4"
    out = [("album", folder), ("video", film)] if folder.is_dir() and film.is_file() else []
    if sample.is_file():
        out.append(("video", sample))
    return out


class Library:
    def __init__(self, studio, folder="runs/library"):
        self.app = studio
        self.index = Index(folder)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.job = dict(active=False, phase="idle")
        self.queries = OrderedDict()
        self.ask_probes = None
        self.reply_context = None
        self.reply_epoch = 0
        self.reranker = Reranker(self)
        self.picker = select_files
        self.text_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='media-query')

    def page(self):
        html = Path(__file__).with_name("library.html").read_text(encoding="utf8")
        return html.replace("__TOKEN__",self.app.token).encode()

    def url(self, mode, sid):
        target = f"{mode}/{sid}"
        code = hmac.new(self.app.token.encode(),target.encode(),hashlib.sha256).hexdigest()[:32]
        return f"/local-media/{code}/{target}"

    def get(self, request):
        path = request.path
        if path == "/library":
            return request.respond(200,self.page(),"text/html; charset=utf-8")
        if path in ("/library.css", "/library.js"):
            mime = "text/css" if path.endswith(".css") else "text/javascript"
            return request.respond(200,Path(__file__).with_name(path[1:]).read_bytes(),mime+"; charset=utf-8")
        match = re.fullmatch(r"/local-media/[0-9a-f]{32}/(thumb|view)/([0-9]{1,16})", path)
        if not match or not hmac.compare_digest(path,self.url(match[1],int(match[2]))):
            return request.respond(403,{})
        sid = int(match[2])
        try:
            if match[1] == "thumb":
                return request.respond(200,self.index.preview(sid),"image/jpeg")
            file,size = self.index.item(sid)
            if file.suffix.lower() in VIDEOS:
                return stream(request,file,size)
            return request.respond(200,jpeg(photo(file,3200),3200,94),"image/jpeg")
        except (ConnectionError,TimeoutError):
            return
        except (OSError,ValueError,SyntaxError):
            return request.respond(404,{"error":"文件已移除或变化，请刷新来源。"})

    def progress(self, **fields):
        with self.lock:
            self.job.update(fields)

    def state(self):
        with self.lock:
            current = self.job.copy()
        return dict(job=current, sources=self.index.sources(), example=bool(example_sources()), photoReview=True, matchCheck=True, memorySearch=True, clarification=True, gradedReplies=True,
                    ready=available(), speech=speech_ready(), explorer=sys.platform == "win32")

    def encoder(self):
        # The same instance and lock as the studio prevent a second model allocation.
        if self.app.matcher is None:
            if not available():
                raise InvalidMedia("缺少 SigLIP 2 本地模型，请在项目里运行 python -m vlm_lab.get_siglip。")
            import torch
            from .question_frames import Matcher
            torch.set_num_threads(min(torch.get_num_threads(),6))
            device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>1500*2**20 else "cpu"
            self.app.matcher = Matcher(device)
        return self.app.matcher

    def _videos(self):
        with self.index.db() as db:
            return [(key,Path(root)) for key,root in db.execute("SELECT id,root FROM sources WHERE kind='video'")]

    def _worker(self, action, key):
        counts = dict(encoded=0, reused=0, skipped=0, removed=0, cues=0)
        failures = []
        try:
            if action in ("refresh","speech","ocr","captions"):
                sources = [self.index.source(key)]
            elif action == "example":
                sources = example_sources()
            else:
                sources = [(action,p) for p in self.picker(action,self.stop)]
            if not sources:
                raise Cancelled
            for num,(kind,root) in enumerate(sources,1):
                check(self.stop)
                self.progress(phase="scan", name=root.name, kind=kind, num=num, size=len(sources),
                              position=0,total=0)
                while not self.app.lock.acquire(timeout=.3):
                    check(self.stop)
                    self.progress(phase="wait")
                try:
                    if action not in ("speech","ocr","captions"):
                        report = self.index.build(kind,root,self.encoder,self.stop,self.progress)
                        for name,v in report.items():
                            counts[name] += v
                    if kind=="video":
                        sid=next((k for k,p in self._videos() if p==root.absolute()),None)
                        mode=action if action in ("ocr","speech","captions") else "auto"
                        if sid:
                            counts["cues"] += captions.update(self.index,sid,self.stop,self.progress,mode)
                except InvalidMedia as exc:
                    failures.append(f"{root.name} · {exc}")
                except (OSError,ValueError):
                    failures.append(f"{root.name} · 读取失败，请检查原文件、格式或权限。")
                finally:
                    self.app.lock.release()
            self.progress(active=False,phase="done",report=counts,errors=failures[:4])
        except Cancelled:
            self.progress(active=False,phase="cancelled",report=counts)
        except Exception as e:
            print("Library indexing:",type(e).__name__,flush=True)
            self.progress(active=False,phase="error",error=str(e) if isinstance(e,InvalidMedia)
                          else "索引中断，请检查可用空间、模型和文件权限。")

    def expire_reply(self):
        with self.lock:
            self.reply_context = None
            self.reply_epoch += 1
            return self.reply_epoch

    def start(self, action, key=""):
        self.expire_reply()
        with self.lock:
            if self.job["active"]:
                raise InvalidMedia("正在建立索引，请等当前任务完成。")
            self.stop.clear()
            self.job = dict(active=True,phase="pick" if action in ("album","video") else "scan",
                            number=time.time_ns()//1000)
            threading.Thread(target=self._worker,args=(action,key),daemon=True).start()
            return self.job.copy()

    def search(self, q, scope, key, offset, mode="balanced", channel="visual", rerank="off", recall=False, detail="", clarify=False):
        begin = time.perf_counter()
        epoch = self.expire_reply()
        vector = None
        if q and (channel!="visual" or scope=="all" and captions.SPOKEN.search(q)):
            channel = channel if channel!="visual" else "words"
            needle = captions.extract(q)
            rows = search_words(self.index,needle,key,channel)
            if not rows and needle!=q:
                rows = search_words(self.index,q,key,channel)
                if rows:
                    needle=q
            return self.page_results(rows,offset,begin,channel,needle)
        hints = memory.describe(q,detail) if q and recall and scope=="album" else None
        q = hints.main if hints else query_text(q)
        cache_key=(q,hints.optional) if hints and hints.optional else q
        if q:
            with self.lock:
                vector = self.queries.get(cache_key)
            if vector is None:
                if not self.app.lock.acquire(blocking=False):
                    raise InvalidMedia("正在处理其他任务，请完成或取消后再搜。")
                try:
                    # Reuse one inference thread instead of recreating the CPU kernel team per request.
                    def text_features():
                        if hints:
                            return memory.vectors(self.encoder(),hints)
                        return photos.encode(self.encoder(),q)
                    vector = self.text_worker.submit(text_features).result()
                    with self.lock:
                        self.queries[cache_key] = vector
                        if len(self.queries)>48:
                            self.queries.popitem(last=False)
                finally:
                    self.app.lock.release()
        full,photo = vector if vector is not None else (None,None)
        matches = self.index.rank(full,scope,key,photo_vector=photo,mode=mode)
        review = None
        if q and scope=="album" and rerank!="off":
            if rerank=="verify":
                matches,review = verify(self,matches,q)
            else:
                matches,review = self.reranker.apply(matches,q,rerank)
        questions = []
        if clarify and q and scope=="album" and offset==0:
            questions = soft.suggest(self, matches, hints.full if hints else q,
                                    bool(review and review.get("weak")))
        result=dict(self.page_results(matches,offset,begin,"visual",q), review=review)
        if questions:
            result["questions"]=questions
            if rerank=="off":
                result["ticket"]=soft.remember(self,epoch,questions,matches,photo,key,mode)
        if hints:
            result["hints"]=dict(main=hints.main,optional=hints.optional)
        return result

    def page_results(self, matches, offset, begin, channel, needle):
        items = matches[offset:offset+36]
        for x in items:
            x.update(thumb=self.url("thumb",x["id"]),view=self.url("view",x["id"]))
        return dict(items=items,total=len(matches),channel=channel,needle=needle,elapsed=round((time.perf_counter()-begin)*1000,1))

    def action(self, data):
        if isinstance(data,dict) and data.get("action")=="reply" and set(data)=={"action","axis","text"}:
            return {"reply":soft.parse(data["axis"],data["text"])}
        if isinstance(data,dict) and data.get("action")=="supplement" and set(data)=={"action","axis","side","strength","ticket"}:
            return soft.supplement(self,data)
        if not isinstance(data,dict) or not set(data) <= {"action","key","q","scope","offset","id","mode","channel","rerank","recall","detail","clarify"}:
            raise InvalidMedia("请求格式有误。")
        action,key = data.get("action"),data.get("key","")
        if not isinstance(key,str) or key and not re.fullmatch("[0-9a-f]{32}",key):
            raise InvalidMedia("来源无效。")
        if action == "state":
            return self.state()
        if action in ("album","video","refresh","example","speech","ocr","captions"):
            return self.start(action,key)
        if action == "cancel":
            with self.lock:
                if self.job["active"]:
                    self.stop.set()
            return {}
        if action == "remove":
            self.expire_reply()
            with self.lock:
                if self.job["active"]:
                    raise InvalidMedia("请先完成索引。")
                self.index.remove(key)
            return {}
        if action == "search":
            query,scope,offset = data.get("q",""),data.get("scope","all"),data.get("offset",0)
            if (not isinstance(query,str) or len(query)>240 or scope not in ("album","video","all") or
                    type(offset) is not int or offset<0):
                raise InvalidMedia("请用 240 字以内的文字描述画面。")
            mode,channel=data.get("mode","balanced"),data.get("channel","visual")
            if mode not in tuple(photos.PRESETS) or channel not in ("visual","words","speech","captions"):
                raise InvalidMedia("筛选方式无效。")
            method=data.get("rerank","off")
            if method not in (*METHODS,"verify"):
                raise InvalidMedia("精排方式无效。")
            recall,detail=data.get("recall",False),data.get("detail","")
            if (type(recall) is not bool or not isinstance(detail,str) or len(detail)>80 or
                    (recall and (scope!="album" or channel!="visual")) or (detail and not recall)):
                raise InvalidMedia("按印象找只用于照片，补充线索限 80 字。")
            clarify=data.get("clarify",False)
            if type(clarify) is not bool or (clarify and (scope!="album" or channel!="visual")):
                raise InvalidMedia("追问只用于照片搜索。")
            return self.search(query,scope,key,offset,mode,channel,method,recall,detail,clarify)
        if action == "neighbors" and type(data.get("id")) is int:
            return [dict(point=t,thumb=self.url("thumb",sid))
                    for sid,t in self.index.neighbors(data["id"])]
        if action == "reveal" and sys.platform == "win32" and type(data.get("id")) is int:
            path,_ = self.index.item(data["id"])
            subprocess.Popen([str(Path(os.environ["SystemRoot"])/"explorer.exe"), "/select,",str(path)])
            return {}
        raise InvalidMedia("未知操作。")

    def post(self, request):
        try:
            length = int(request.headers.get("Content-Length","0"))
            if not 0 < length <= 4096:
                return request.reject_upload(413,"请求超出限制。")
            data = json.loads(request.rfile.read(length))
            result = self.action(data)
        except InvalidMedia as exc:
            return request.respond(400,dict(error=str(exc)))
        except (OSError,ValueError,OverflowError,RecursionError):
            return request.respond(400,dict(error="请检查请求和原文件，必要时刷新来源。"))
        except Exception as exc:
            print("Library:",type(exc).__name__,flush=True)
            return request.respond(500,dict(error="读取本地索引或模型失败，请检查启动窗口。"))
        return request.respond(200,result)
