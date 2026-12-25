"""Download and validate the LLaVA-1.5 7B HF checkpoint via ModelScope."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from .download import checksum

ROOT = Path("models/llava")
BASE = "https://modelscope.cn/models/llava-hf/llava-1.5-7b-hf/resolve/master/"


def fetch(item):
    name, digest = item
    dest = ROOT / name
    if dest.exists():
        if checksum(dest) != digest:
            raise ValueError(f"Unexpected file {dest}")
        return
    temp = ROOT / (name + ".part")
    if name == "tokenizer.json":
        # This endpoint may serve a valid Content-Range with status 200.
        data = bytearray()
        size = 3619380
        for _ in range(32):
            pos = len(data)
            headers = {"Range": f"bytes={pos}-{min(size-1, pos+499999)}"}
            try:
                with requests.get(BASE + name, headers=headers, timeout=30) as r:
                    r.raise_for_status()
                    if len(r.content) == size:
                        data = r.content
                    elif r.headers.get("Content-Range", "").startswith(f"bytes {pos}-"):
                        data.extend(r.content)
            except requests.RequestException:
                continue
            if len(data) == size:
                break
        temp.write_bytes(data)
        if checksum(temp) != digest:
            raise ValueError("Invalid tokenizer download")
        temp.replace(dest)
        return
    for attempt in range(6):
        try:
            start = temp.stat().st_size if temp.exists() else 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(BASE + name, headers=headers, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                if r.status_code == 206 and not r.headers["Content-Range"].startswith(f"bytes {start}-"):
                    raise ValueError("range mismatch")
                with temp.open("ab" if r.status_code == 206 else "wb") as out:
                    for chunk in r.iter_content(1024 * 1024):
                        out.write(chunk)
            if checksum(temp) != digest:
                raise ValueError(f"Check version or move invalid partial file {temp}")
            temp.replace(dest)
            print("verified", name, flush=True)
            return
        except requests.RequestException as error:
            print(name, type(error).__name__, flush=True)
            if attempt == 5:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("llava_files.json").read_text())
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, manifest.items()))
