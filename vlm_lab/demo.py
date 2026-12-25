"""Build a local-only interactive archive or serve custom questions on localhost."""
import argparse
import base64
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import secrets

from PIL import Image, ImageOps
from .gqa import ROOT
from .results import load


def picture(im):
    buffer = BytesIO()
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((480, 480))
    im.save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def payload(folder):
    local = {p["image"]: p for p in load(ROOT/"pairs.json")}
    pairs = (load(folder/"records.json") if (folder/"records.json").exists()
             else [load(p) for p in sorted(folder.glob("pair-*.json"))])
    design = load(folder/"design.json")
    for p in pairs:
        image_id = p["image"]
        with Image.open(ROOT/(image_id+".jpg")) as im:
            p["photo"] = picture(im)
            p["size"] = im.size
        for q, ref in zip(p["rows"], local[image_id]["items"], strict=True):
            assert q["qid"] == ref["qid"]
            q.update(question=ref["question"], answer=ref["answer"], box=ref["box"])
    if not pairs:
        raise ValueError("No complete samples")
    return dict(pairs=pairs, budget=design["budget"], config=design["config"])


def page(data):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("/*EMBED*/null", serialized).encode("utf8")


@lru_cache(maxsize=1)
def engine():
    from .llava import Runner
    return Runner()


def predict(body, data):
    from .policy import Policy
    if body.get("mode") not in {"adaptive", "fixed", "fusion", "uniform", "zip"}:
        raise ValueError("Unsupported mode")
    text = str(body["question"]).strip()
    if not 1 <= len(text) <= 240 or "<image>" in text:
        raise ValueError("Use a short question")
    with Image.open(BytesIO(base64.b64decode(body["image"], validate=True)), formats=("JPEG", "PNG", "WEBP")) as src:
        if src.width * src.height > 16000000:
            raise ValueError("Image is too large")
        im = ImageOps.exif_transpose(src).convert("RGB")
    cfg = Policy(**dict(data["config"], mass=max(.1, min(.99, float(body["mass"])))))
    model = engine()
    records = {m: model.run(im, text, m, cfg, data["budget"]) for m in ("full", body["mode"])}
    return dict(photo=picture(im), size=im.size, image="本机推理",
                rows=[dict(question=text, results=records, kind="自定义")])


def serve(data, port):
    data["nonce"] = secrets.token_urlsafe(24)
    html = page(data)
    host = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, content, kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind+"; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path != "/" or self.headers.get("Host") != host:
                return self.send(404, b"{}")
            self.send(200, html, "text/html")

        def do_POST(self):
            if (self.path != "/predict" or self.headers.get("Host") != host or
                    self.headers.get("Origin") != "http://"+host or
                    self.headers.get("X-Demo") != data["nonce"]):
                return self.send(403, b"{}")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 12*1024*1024:
                    return self.send(413, b"{}")
                data_in = json.loads(self.rfile.read(length))
                result = predict(data_in, data)
            except (ValueError, KeyError, OSError, TypeError, Image.DecompressionBombError):
                return self.send(400, b"{}")
            except Exception as exc:
                print(type(exc).__name__, str(exc)[:200], flush=True)
                return self.send(500, b"{}")
            self.send(200, json.dumps(result).encode())

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print("http://"+host, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", default=Path("examples/gqa"), type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    data = payload(args.records)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(page(data))
    else:
        serve(data, args.port)
