"""Fetch only the pinned model assets. Never execute code from the model repository."""
import argparse
import hashlib
import json
from pathlib import Path

import requests

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
BASE = {
    "modelscope": f"https://modelscope.cn/models/{MODEL}/resolve/master",
    "huggingface": f"https://huggingface.co/{MODEL}/resolve/main",
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("models/smolvlm"))
    parser.add_argument("--source", choices=BASE, default="modelscope")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    manifest = Path(__file__).with_name("model_files.json")
    for name, expected in json.loads(manifest.read_text(encoding="utf-8")).items():
        if Path(name).name != name or name in (".", "..") or ":" in name:
            raise ValueError("Unexpected filename")
        target = args.dest / name
        if target.exists():
            if checksum(target) != expected:
                raise ValueError(f"Unexpected file {target}. Choose a new destination.")
            print("verified", name)
            continue
        partial = target.with_suffix(target.suffix + ".part")
        print("fetch", name, flush=True)
        with requests.get(f"{BASE[args.source]}/{name}", stream=True, timeout=(15, 90)) as r:
            r.raise_for_status()
            with partial.open("wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    f.write(chunk)
        if checksum(partial) != expected:
            raise ValueError(f"Checksum mismatch for {name}. Check the upstream version.")
        partial.replace(target)


if __name__ == "__main__":
    main()
