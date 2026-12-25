"""Download pinned SmolVLM2 and TempCompass assets to ignored folders."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import requests
from .download import checksum

MODEL = Path("models/video")
DATA = Path("data/tempcompass")


def get(job):
    url, target, digest = job
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if checksum(target) != digest:
            raise ValueError(f"Unexpected content in {target}")
        return
    temp = target.with_suffix(target.suffix+".part")
    for retry in range(8):
        try:
            pos = temp.stat().st_size if temp.exists() else 0
            hdr = {"Range": f"bytes={pos}-"} if pos else {}
            with requests.get(url, stream=True, timeout=(10, 60), headers=hdr) as resp:
                resp.raise_for_status()
                cr = resp.headers.get("Content-Range", "")
                if cr and not cr.startswith(f"bytes {pos}-"):
                    raise IOError("Unexpected byte offset")
                with temp.open("ab" if cr else "wb") as out:
                    for chunk in resp.iter_content(64*1024):
                        out.write(chunk)
            if checksum(temp) != digest:
                raise ValueError(f"Hash mismatch {target}")
            temp.replace(target)
            print("verified", target, flush=True)
            return
        except requests.RequestException as e:
            if retry == 7:
                raise
            print(type(e).__name__, target, flush=True)
            time.sleep(2+retry)


def main():
    info = json.loads(Path(__file__).with_name("video_files.json").read_text())
    jobs = []
    for section, route, root in [("data", "datasets/lmms-lab/TempCompass", DATA),
                                  ("files", "models/"+info["model"], MODEL)]:
        for name, digest in info[section].items():
            jobs.append((f"https://modelscope.cn/{route}/resolve/master/{name}", root/Path(name).name, digest))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(get, jobs))


if __name__ == "__main__":
    main()
