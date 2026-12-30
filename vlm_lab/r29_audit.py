"""Optional local dHash audit. No thumbnail or fingerprint image is published."""
from pathlib import Path
from .r28_audit import signature,distances
from .r29_data import OUT,ROOT,load,lines,check,dump


def main():
    old=[]
    for folder,source in (("runs/changes/new","changes/scores"),("data/r27/video","adaptive/videos"),
                          ("data/r28/video","retention/video"),("data/r28/objects","retention/objects")):
        expected={r["frames"] for r in lines(Path("examples")/(source+".jsonl"))}
        files=sorted(Path(folder).glob("*.npz"))
        check(len(files)==len(expected),"Incomplete earlier archive")
        old.extend(signature(p,expected) for p in files)
    plan=load(OUT/"plan.json")
    a,b,c=([signature(ROOT/"video"/(r["name"]+".npz"),{m[2]}) for r,m in
            zip(load(ROOT/(k+".json")),plan["inputs"][k],strict=True)] for k in ("fit","dev","test"))
    result=dict(bits=512,prior=len(old),fit_dev=distances(a,b),test_train=distances(c,a+b),
                internal=distances(c),historical=distances(a+b+c,old))
    print(result)
    dump(OUT/"screen.json",result)


if __name__=="__main__":
    main()
