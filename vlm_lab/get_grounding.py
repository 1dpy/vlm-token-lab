"""Install the optional Grounding DINO Tiny model with per-file SHA-256 checks."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .get_video import get

MODEL = Path("models/grounding-dino-tiny")
SPEC = json.loads(Path(__file__).with_name("grounding_files.json").read_bytes())


def available():
    return all((MODEL/name).is_file() for name in SPEC["files"])


def main():
    url = "https://modelscope.cn/models/" + SPEC["model"] + "/resolve/master/"
    jobs = [(url+name, MODEL/name, sha) for name,sha in SPEC["files"].items()]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(get, jobs))


if __name__ == "__main__":
    main()
