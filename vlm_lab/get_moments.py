"""Install just the two files needed for the MVBench Action Localization study."""
from pathlib import Path
import json
from .get_video import get

ROOT = Path("data/moments")
URL = "https://modelscope.cn/datasets/OpenGVLab/MVBench/resolve/master/"
FILES = json.loads(Path(__file__).with_name("moment_files.json").read_bytes())

if __name__ == "__main__":
    for name, digest in FILES.items():
        get((URL+name, ROOT/Path(name).name, digest))
