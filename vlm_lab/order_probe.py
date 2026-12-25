"""Development-only controls for temporal and multiple-choice sensitivity."""
import argparse
from pathlib import Path

import numpy as np

from .paired_media import video_split

END = "\nAnswer with the letter only."


def rotations(question, choices):
    """A→B→C cyclic permutations. mapping[j] is the original semantic choice."""
    stem, *options = question.splitlines()
    if len(options) != len(choices) or any(not line.startswith(f"{c}. ")
                                            for c, line in zip(choices, options)):
        raise ValueError("Expected one line per labeled option")
    for offset in range(len(options)):
        mapping = choices[offset:] + choices[:offset]
        lines = [f"{c}. " + options[choices.index(src)][3:] for c, src in zip(choices, mapping)]
        rotated = "\n".join([stem, *lines])
        if offset == 0 and rotated != question:
            raise ValueError("Permutation would change the baseline prompt")
        yield rotated + END, mapping


def restore(logits, mapping, choices):
    if len(logits) != len(choices) or sorted(mapping) != sorted(choices):
        raise ValueError("Bad choice mapping")
    return [logits[mapping.index(c)] for c in choices]


def summarize(records):
    names = ("original", "rotate_once", "cycle_mean", "reverse_delta", "cycle_delta", "static")
    result = {}
    for name in names:
        correct = both = different = changed = 0
        for row in records:
            choices, labels = row["choices"], row["labels"]
            predictions = []
            for side in row["views"]:
                f, b = np.asarray(side["ordered"]), np.asarray(side["backwards"])
                scores = {"original": f[0], "rotate_once": f[1], "cycle_mean": f.mean(0),
                          "reverse_delta": f[0] - b[0], "cycle_delta": (f-b).mean(0),
                          "static": side["static"]}
                pred = choices[int(np.argmax(scores[name]))]
                predictions.append(pred)
                changed += pred != choices[int(f[0].argmax())]
            correct += sum(a == b for a, b in zip(predictions, labels, strict=True))
            both += predictions == labels
            different += predictions[0] != predictions[1]
        result[name] = dict(correct=correct, both=both, different=different, changed=changed)
    return result


def run(runner, pair):
    import torch
    from .media import frames_for
    choices = pair["choices"]
    out = {k: pair[k] for k in ("source", "labels", "choices", "dim")}
    out["views"] = []
    with torch.inference_mode():
        for suffix in ("", "_reverse"):
            frames, times = frames_for(pair["source"] + suffix)
            f, _ = runner.encode(frames)
            backward = f.reshape(8, 64, -1).flip(0).reshape_as(f)
            static = f[:64].repeat(8, 1)
            log = dict(ordered=[], backwards=[])
            for text, mapping in rotations(pair["question"], choices):
                ids, _ = runner.prompt(text, times)

                def score(features):
                    args = runner.inputs(ids, features, list(range(len(features))))
                    return restore(runner.predict(args, choices)[1], mapping, choices)

                log["ordered"].append(score(f))
                log["backwards"].append(score(backward))
                if mapping == choices:
                    log["static"] = score(static)
            out["views"].append(log)
    return out


def main():
    from .media import VideoRunner
    from .benchmark import save
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/order-dev"))
    args = p.parse_args()
    dev, _ = video_split()
    args.out.mkdir(parents=True, exist_ok=True)
    runner = VideoRunner()
    records = []
    for pair in dev:
        records.append(run(runner, pair))
        save(args.out/"records.json", records)
        print(len(records), pair["source"], flush=True)
    stats = summarize(records)
    save(args.out/"summary.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
