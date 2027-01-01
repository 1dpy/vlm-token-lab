"""Install optional, pinned offline speech assets. Run explicitly, never on import."""
import hashlib
import importlib.util
from pathlib import Path
import shutil
import tarfile
import tempfile

MODEL = Path("models/sensevoice")
ROOT = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
BUNDLE = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
ARCHIVE = "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"
DIGESTS = {
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
    "silero_vad.onnx": "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
}


def ready():
    return (all((MODEL/name).is_file() for name in DIGESTS)
            and importlib.util.find_spec("sherpa_onnx") is not None)


def verified(path, name):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != DIGESTS[name]:
            raise ValueError(f"Checksum mismatch for {name}")


def main():
    from .get_video import get
    MODEL.mkdir(exist_ok=True,parents=True)
    missing = set()
    for name in DIGESTS:
        if (MODEL/name).exists():
            verified(MODEL/name, name)
        else:
            missing.add(name)
    with tempfile.TemporaryDirectory(dir=MODEL) as tmp:
        vad = "silero_vad.onnx"
        if vad in missing:
            get((ROOT+vad, Path(tmp)/vad, DIGESTS[vad]))
        if missing-{vad}:
            archive = Path(tmp)/(BUNDLE+".tar.bz2")
            get((ROOT+archive.name, archive, ARCHIVE))
            with tarfile.open(archive,mode="r|bz2") as t:
                for member in t:
                    name = Path(member.name).name
                    if member.isfile() and name in missing-{vad} and member.name == BUNDLE+"/"+name:
                        with (Path(tmp)/name).open("wb") as out:
                            shutil.copyfileobj(t.extractfile(member),out)
        for name in missing:
            verified(Path(tmp)/name,name)
            (Path(tmp)/name).rename(MODEL/name)
    print("Speech assets verified. Runtime ready:",ready())


if __name__ == "__main__":
    main()
