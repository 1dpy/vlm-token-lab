"""Reconstruct just the historical inputs R27 needs from a clean checkout."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import os
from .r27_data import ROOT, PUBLIC, old, dump, TASKS
from .r27_results import check, load, lines, hist
from . import sealed


@contextmanager
def exclusions(root):
    """The frozen reader needs only ID and digest. Keep this view out of historical data."""
    groups = {k: [] for k in sealed.SETS}
    for image, digest, group, _ in lines(sealed.PUBLIC / "prior.jsonl"):
        groups[group].append(dict(image=image, sha256=digest))
    groups["final/queries"] = [
        dict(image=r["image"], sha256=r["sha256"]) for r in lines(sealed.PUBLIC / "image.jsonl")
    ]
    for k, group in groups.items():
        dump(root / (k + ".json"), group)
    previous = sealed.ROOT
    try:
        sealed.ROOT = root
        rows = sealed.prior() + groups["final/queries"]
        check({r["image"]: r["sha256"] for r in rows} == hist()[1], "History changed")
        yield
    finally:
        sealed.ROOT = previous


def training(fetch):
    from . import bridge_data as bridge, semantic_data as sem, get_moments as old_meta
    from .get_video import get
    if fetch:
        for folder, files in ((bridge.DATA, {t: bridge.HASHES[t] for t in TASKS[:2]}),
                              (sem.ROOT, sem.METADATA),
                              (old_meta.ROOT, {"action_localization": sem.METADATA["action_localization"]})):
            for t, d in files.items():
                get((bridge.URL + "json/" + t + ".json", folder / (t + ".json"), d))
        get((bridge.URL + "video/" + bridge.MOMENTS.name, bridge.MOMENTS, bridge.MOMENTS_HASH))
    history = load(PUBLIC / "fit.json")["history"]
    remote = None
    with ZipFile(bridge.MOMENTS) as archive:
        for entry, record in zip(old(), history, strict=True):
            phase, task, _, source, path, row = entry
            check((phase, task, source) == (record["phase"], TASKS[record["task"]], record["source"]),
                  "Unexpected training split")
            name = Path(row["video"]).name
            if task == TASKS[0]:
                raw = archive.read("Moments_in_Time_Raw/videos/" + row["video"])
            else:
                check(name == row["video"] or path is not None, "Invalid clip name")
                path = path or bridge.DATA / task / name
                if not path.exists() and fetch:
                    if remote is None:
                        remote = bridge.Remote("star")
                        with ZipFile(remote) as f:
                            index = {Path(i.filename).name: i for i in f.infolist() if i.filename.endswith(".mp4")}
                    raw = bridge.member(remote.url, index[name])
                    check(sha256(raw).hexdigest() == record["sha"], "Unexpected download")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw)
                raw = path.read_bytes()
            check(sha256(raw).hexdigest() == record["sha"], "Historical file changed")
    print("Verified all 320 historical source files.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "check", "images", "infer-images"))
    mode = p.parse_args().mode
    if mode == "train":
        training(True)
        return
    with exclusions(ROOT / "exclusions"):
        if mode == "check":
            training(False)
        elif mode == "images":
            from . import gqa, r27_data
            gqa.ROOT.mkdir(exist_ok=True, parents=True)
            for archive, name in [("questions1.2.zip","val_balanced_questions.json"),
                                  ("sceneGraphs.zip","val_sceneGraphs.json")]:
                src, dst = gqa.ROOT / name, sealed.ROOT / name
                if not src.exists():
                    gqa.metadata(archive, name)
                if not dst.exists():
                    os.link(src, dst)
                check(src.samefile(dst), "Stale metadata link")
            r27_data.fetch_image()
        else:
            from .r27_image import run
            run()


if __name__ == "__main__":
    main()
