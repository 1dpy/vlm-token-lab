"""Local-only inference studio. Start at the repository root with --open."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import unquote
import webbrowser

from PIL import ImageOps

from .studio_io import LIMITS, MODES, SAMPLES, InvalidMedia, decode, sample, validate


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
        self.engine = engine
        self.decoded = None
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.stage = "idle"

    def clear(self):
        self.decoded = None
        if self.engine is not None:
            self.engine.clear(unload=True)

    def home(self):
        available = {k:Path(v[0]).is_file() for k,v in SAMPLES.items()}
        page = Path(__file__).with_name("studio.html").read_text(encoding="utf8")
        return page.replace("__LAB_TOKEN__",self.token).replace("/*SAMPLES*/null",json.dumps(available)).encode()

    def predict(self, data, kind, mode, question, reuse, replay=False):
        text,choices = validate(kind,mode,question)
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
        result = self.engine.predict(kind,frames,times,text,choices,mode,digest,reuse,**extra)
        self.stage = "render"
        if not hit:
            photos = [preview(f,kind) for f in frames]
            # Bound the eight decoded RGB frames to roughly 64 MiB of RAM.
            if reuse and kind == "video" and sum(f.width*f.height for f in frames) <= 16_800_000:
                self.decoded = digest, frames, times, photos
        result.update(loaded=loaded, decode_ms=round(decode_ms,2), decode_hit=hit,
                      question=text, photos=photos)
        return result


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
            if self.path=="/":
                return self.respond(200,app.home(),"text/html; charset=utf-8")
            if self.headers.get("X-Lab") != app.token:
                return self.respond(403,{})
            if self.path=="/progress":
                return self.respond(200,dict(stage=app.stage))
            for key,mime in (("image","image/jpeg"),("video","video/mp4")):
                if self.path=="/sample/"+key:
                    try:
                        return self.respond(200,sample(key),mime)
                    except (OSError,KeyError):
                        return self.respond(404,{"error":"未找到本地示例，请上传自己的文件。"})
            return self.respond(404,{})

        def do_POST(self):
            if (not self.allowed() or self.headers.get("X-Lab")!=app.token or
                    self.headers.get("Origin")!="http://"+self.headers.get("Host","")):
                return self.respond(403,{"error":"页面已失效，请刷新。"})
            if not app.lock.acquire(blocking=False):
                return self.respond(409,{"error":"上一条推理仍在进行，请稍后再试。"})
            try:
                if self.path=="/clear":
                    app.clear()
                    return self.respond(200,{"ok":True})
                if self.path!="/predict":
                    return self.respond(404,{})
                kind = self.headers.get("X-Kind","")
                if kind not in MODES:
                    raise InvalidMedia("请选择图片或视频。")
                try:
                    size = int(self.headers.get("Content-Length","0"))
                except ValueError:
                    size=0
                if not 0 < size <= LIMITS[kind]:
                    return self.respond(413,{"error":"文件为空或超出大小限制。"})
                data = self.rfile.read(size)
                if len(data)!=size:
                    raise InvalidMedia("文件接收不完整。")
                question = unquote(self.headers.get("X-Question",""))
                out = app.predict(data,kind,self.headers.get("X-Mode",""),question,
                                  self.headers.get("X-Reuse")=="1",self.headers.get("X-Replay")=="1")
                return self.respond(200,out)
            except InvalidMedia as e:
                return self.respond(400,{"error":str(e)})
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
                app.stage = "idle"
                app.lock.release()

    return ThreadingHTTPServer(("127.0.0.1",port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8766,help="0 selects an available loopback port")
    parser.add_argument("--open",action="store_true",help="Open the studio in your default browser")
    parser.add_argument("--check",action="store_true",help="Check the local installation without loading weights")
    args=parser.parse_args()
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
        return
    try:
        host=server(args.port)
    except OSError:
        print("Port unavailable. If an instance is open, use it or run with --port 0.")
        raise SystemExit(1)
    with host:
        url = f"http://127.0.0.1:{host.server_port}/"
        print("VLM Token Lab  |  Ctrl+C to stop\n"+url,flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            host.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=="__main__":
    main()
