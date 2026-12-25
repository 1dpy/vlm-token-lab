"""Frozen, source-paired TempCompass study. All inference is local, one video at a time."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import transformers

from .benchmark import save
from .download import checksum
from .evidence import Settings, make_plan, apply_plan
from .get_video import MODEL, DATA
from .media import frames_for, VideoRunner
from .order_probe import END
from .paired_media import video_split

GRID = (8, 8, 8)
MODES = ("full", "frame", "single", "pair", "merge", "joint",
         "dual_single", "dual_pair", "dual_merge", "dual")
SPEED = ("full", "frame", "single", "joint", "dual")


def flip_blocks(kept):
    """Invert frame order without reversing spatial order within each sparse block."""
    if not kept or kept != sorted(set(kept)) or kept[0] < 0 or kept[-1] >= 512:
        raise ValueError("Expected nonempty sorted unique visual positions")
    new = [(7 - t//64)*64 + t%64 for t in kept]
    perm = sorted(range(len(new)), key=new.__getitem__)
    return [new[i] for i in perm], perm


def verify_assets():
    policy = Path(__file__).with_name("video_files.json")
    manifest = json.loads(policy.read_text())
    for section, root in (("data", DATA), ("files", MODEL)):
        for name, expected in manifest[section].items():
            if checksum(root/Path(name).name) != expected:
                raise ValueError(f"Asset mismatch: {name}")
    return checksum(policy)


def design(split, sources, dev, asset):
    here = Path(__file__).parent
    versions = {name: checksum(here/name) for name in
                ("video_study.py", "media.py", "evidence.py", "paired_media.py", "order_probe.py")}
    return dict(schema=1, split=split, grid=list(GRID), policy=asdict(Settings()), files=versions,
                manifest=asset, torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, modes=list(MODES),
                speed=list(SPEED), dev=[r["source"] for r in dev],
                sources=[r["source"] for r in sources])


def prepare(runner, frames, times, text, mode):
    ids, span = runner.prompt(text+END, times)
    v, pixels = runner.encode(frames)
    if mode == "full":
        return ids, v, pixels, None, None
    neutral, ref = runner.prompt("Describe this video.", times)

    def probe(visual):
        return (runner.score(ids, span, visual), runner.score(neutral, ref, visual))

    forward = probe(v)
    reverse = None
    if mode in ("all", "dual"):
        reverse = probe(v.reshape(8, 64, -1).flip(0).reshape_as(v))
    return ids, v, pixels, forward, reverse


def plan(mode, v, forward, reverse, baseline=None):
    if mode == "full":
        return None
    if mode not in MODES:
        raise ValueError(mode)
    if baseline is None:
        baseline = make_plan(v, *forward, GRID, pairs=False, fuse=False)
    if mode == "single":
        return baseline
    if mode.startswith("dual") and reverse is None:
        raise ValueError("Missing reverse probe")
    return make_plan(v, *forward, GRID, budget=len(baseline.kept),
                     pairs=mode in ("pair", "joint", "dual_pair", "dual"),
                     fuse=mode in ("merge", "joint", "dual_merge", "dual"),
                     per_frame=(mode == "frame"), reverse=reverse if mode.startswith("dual") else None)


def replay(runner, ids, v, chosen, choices, diagnostic):
    kept = chosen.kept if chosen is not None else list(range(512))
    features = apply_plan(v, chosen) if chosen is not None else v
    pred, logits = runner.predict(runner.inputs(ids, features, kept), choices)
    if not diagnostic:
        return pred, logits
    # Same features and assignments in both readings, including sparse frames.
    moved, perm = flip_blocks(kept)
    _, back = runner.predict(runner.inputs(ids, features[perm], moved), choices)
    delta = np.subtract(logits, back)
    return dict(pred=pred, logits=logits, back=back, delta_pred=choices[int(delta.argmax())],
                kept=kept if chosen else [], swaps=chosen.swaps if chosen else [],
                links=chosen.links if chosen else [])


@torch.inference_mode()
def evaluate(runner, frames, times, text, choices):
    ids, v, pixels, forward, reverse = prepare(runner, frames, times, text, "all")
    baseline = plan("single", v, forward, reverse)
    modes = {}
    for mode in MODES:
        chosen = plan(mode, v, forward, reverse, baseline)
        modes[mode] = replay(runner, ids, v, chosen, choices, True)
    direct = dict(input_ids=ids[None], pixel_values=pixels, attention_mask=torch.ones_like(ids[None]))
    if runner.predict(direct, choices) != (modes["full"]["pred"], modes["full"]["logits"]):
        raise RuntimeError("Full replay differs from direct pixel inference")
    return dict(times=times, k=len(baseline.kept), choices=choices, modes=modes, verified=True,
                attention=[x.tolist() for x in (*forward, *reverse)])


@torch.inference_mode()
def measure(runner, frames, times, text, choices, mode):
    # Start from RGB frames already in memory; no pre-computed features or masks.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ids, v, _, forward, reverse = prepare(runner, frames, times, text, mode)
    chosen = plan(mode, v, forward, reverse)
    pred, logits = replay(runner, ids, v, chosen, choices, False)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start)*1000
    return dict(mode=mode, ms=round(ms, 3), mib=round(torch.cuda.max_memory_allocated()/2**20, 3),
                k=len(chosen.kept) if chosen else 512, pred=pred, logits=logits)


def timing(runner, sources, dest):
    results = []
    for i, src in enumerate(sources[:4]):
        for j, suffix in enumerate(("", "_reverse")):
            frames, times = frames_for(src["source"]+suffix)
            args = (runner, frames, times, src["question"], src["choices"])
            if not i and not j:
                for m in SPEED:
                    measure(*args, m)
            for trial in range(3):
                offset = (6*i+3*j+trial) % len(SPEED)
                for m in SPEED[offset:]+SPEED[:offset]:
                    item = measure(*args, m)
                    item.update(source=src["source"], index=j, trial=trial)
                    results.append(item)
    save(dest/"timing.json", results)


def run(split, dest):
    asset = verify_assets()
    dev, test = video_split()
    if (len(dev), len(test), len({x["source"] for x in dev+test})) != (12, 72, 84):
        raise ValueError("Unexpected split")
    sources = dev if split == "dev" else test
    dest.mkdir(parents=True, exist_ok=True)
    config = design(split, sources, dev, asset)
    manifest = dest/"design.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Study configuration changed; use a fresh directory")
    if not manifest.exists() and (list(dest.glob("source-*.json")) or (dest/"timing.json").exists()):
        raise ValueError("Unversioned partial records")
    save(manifest, config)
    runner = VideoRunner()
    start = time.perf_counter()
    for i, source in enumerate(sources):
        path = dest/f"source-{i:03}.json"
        if path.is_file():
            if json.loads(path.read_text())["source"] != source["source"]:
                raise ValueError(path)
            continue
        pair = dict(source=source["source"], dim=source["dim"], rows=[])
        for j, suffix in enumerate(("", "_reverse")):
            frames, times = frames_for(source["source"]+suffix)
            record = evaluate(runner, frames, times, source["question"], source["choices"])
            # The answer key is first used here, after both sets of predictions.
            for row in record["modes"].values():
                row["correct"] = row["pred"] == source["labels"][j]
                row["delta_correct"] = row["delta_pred"] == source["labels"][j]
            pair["rows"].append(record)
        save(path, pair)
        print(split, i+1, "of", len(sources), round(time.perf_counter()-start, 1), "s", flush=True)
    if not (dest/"timing.json").exists():
        timing(runner, sources, dest)
    print(split, "finished", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    run(args.split, args.out or Path("runs/video-"+args.split))
