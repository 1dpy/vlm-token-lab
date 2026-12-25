"""Post-hoc exact top-score tie audit of archived MCQ logits. No labels needed."""
import argparse
import gzip
import json
import math
from pathlib import Path


def audit(pairs):
    methods = list(pairs[0]["rows"][0]["modes"])
    records = []
    for pair in pairs:
        if len(pair["rows"]) != 2:
            raise ValueError("Expected two presentations per source")
        for reverse, row in enumerate(pair["rows"]):
            options = row["choices"]
            if len(options) < 2 or len(set(options)) != len(options):
                raise ValueError("Invalid choices")
            for method in methods:
                run = row["modes"][method]
                scores = run["logits"]
                if len(options) != len(scores) or not all(map(math.isfinite, scores)):
                    raise ValueError("Invalid option scores")
                winners = "".join(c for c, s in zip(options, scores) if s == max(scores))
                if run["pred"] != winners[0] or type(run["correct"]) is not bool:
                    raise ValueError("Invalid recorded decision or label")
                records.append(dict(source=pair["source"], reverse=reverse, method=method,
                                    winners=winners, correct=run["correct"]))
    ties = [r for r in records if len(r["winners"]) > 1]
    stats = {}
    for method in methods:
        own = [r for r in records if r["method"] == method]
        tied = [r for r in ties if r["method"] == method]
        correct = sum(r["correct"] for r in own)
        ambiguous = sum(r["correct"] for r in tied)
        stats[method] = dict(n=len(own), correct=correct, ties=len(tied), tied_correct=ambiguous,
                             unique_correct=correct-ambiguous)
    # Drop the same rows from both sides for each contrast, so denominators match.
    comparisons = {}
    for method in methods:
        if method == "full":
            continue
        skip = {(t["source"], t["reverse"]) for t in ties if t["method"] in (method,"full")}
        aligned = [r for r in records if (r["source"],r["reverse"]) not in skip]
        def count(m):
            return sum(r["correct"] for r in aligned if r["method"] == m)
        comparisons[method] = dict(n=stats["full"]["n"]-len(skip), full=count("full"), method=count(method))
    return dict(methods=stats, both_unique_vs_full=comparisons, cases=ties)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/video-test/records.json.gz"))
    parser.add_argument("--out", type=Path, default=Path("runs/score-ties.json"))
    args=parser.parse_args()
    with gzip.open(args.input,"rt",encoding="utf8") as src:
        result = audit(json.load(src))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",encoding="utf8")
    print(result["methods"]["dual"], result["both_unique_vs_full"]["dual"])


if __name__ == "__main__":
    main()
