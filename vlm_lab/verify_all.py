"""Recompute archived summaries, without downloading media or loading model weights."""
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
            ("14","refine_results",None),
            ("17","chat_results",None),
            ("18","moment_results",None),
            ("18","group_results",None),
            ("18","group_results","--hold"),
            ("19","timeline_results",None),
            ("19","vote_results",None),
            ("19","attribute_results",None),
            ("19","attribute_results","--confirm"),
            ("20","person_results",None),
            ("20","zh_results",None),
            ("21","direction_results",None),
            ("21","rank_results",None),
            ("22","sealed_results",None),
            ("22","position_check",None),
            ("23","bridge_results",None),
            ("24","semantic_results",None),
            ("25","state_results",None),
            ("26","change_results",None),
            ("27","r27_results",None),
            ("28","r28_results",None),
            ("29","r29_results",None),
            ("30","r30_probe",None),
            ("31","r31_results",None),
            ("32","r32_results",None),
            ("32","r32_contrasts",None),
            ("32","r32_attribution",None),
            ("33","r33_results",None),
            ("33","r33_recovery",None),
            ("34","r34_results",None),
            ("34","r34_stability",None),
            ("35","r35_results",None),
            ("35","r35_flips",None),
            ("36","r36_results",None),
            ("36","r36_audit",None),
            ("36","r36_stability",None)]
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
    print(f"{len(jobs)} checks passed. No model weights or raw media were loaded.")


if __name__=="__main__":
    verify()
