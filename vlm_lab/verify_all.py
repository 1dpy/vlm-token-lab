"""Recompute seven published experiments from numeric records, without running inference."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def verify():
    root=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="vlm-records-") as temp:
        tmp=Path(temp)
        jobs=[
            ("05","results","examples/gqa"),
            ("07","video_results","examples/video-test"),
            ("10","detail_results","examples/detail/hold"),
            ("11","fusion_results","hold"),
            ("12","temporal_results","fresh"),
            ("12","temporal_results","revisit"),
            ("12","temporal_precision",None),
            ("13","replay_results","dev"),
            ("13","replay_results","fresh"),
            ("13","replay_results","revisit"),
            ("14","refine_results",None)]
        for number,module,source in jobs:
            args=[sys.executable,"-m","vlm_lab."+module]
            if source:
                args.append(source)
            out=None
            if source and source.startswith("examples/"):
                out=tmp/number
                args.append(str(out))
            run=subprocess.run(args,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if run.returncode:
                sys.stderr.buffer.write(run.stdout)
                raise SystemExit(run.returncode)
            if out:
                reference=json.loads((root/source/"summary.json").read_bytes())
                computed=json.loads((out/"summary.json").read_bytes())
                if computed!=reference:
                    raise ValueError("Summary mismatch: "+source)
            print("OK",number,module,source or "",flush=True)
    print("Seven studies checked. No weights or raw media were loaded.")


if __name__=="__main__":
    verify()
