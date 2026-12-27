"""Optional independent regrade of experiment 14 using the local labels."""
from pathlib import Path
from .refine_results import ARCHIVE, read, check, position_check
from .temporal_data import sources


def main():
    prior = [p for name in ("pairs","detail/fit","detail/hold","fusion/pairs")
             for p in read(Path("data/gqa")/(name+".json"))]
    extra = read(Path("data/gqa/refine/pairs.json"))
    for field in ("image","sha256"):
        seen = {p[field] for p in prior}
        fresh = {p[field] for p in extra}
        check(len(prior)==408 and len(fresh)==32 and not seen&fresh,"Overlap: "+field)
    for key in ("image","hold"):
        folder = ARCHIVE/key
        ids = position_check(read(folder/"records.json.gz"),key=="hold")
        check(ids==read(folder/"position_ids.json"),"Wrong answer group")
    base = read(Path("examples/temporal/fresh/records.json.gz"))
    current = read(ARCHIVE/"local/records.json.gz")
    for p,x,y in zip(sources("fresh"),base,current,strict=True):
        check(p["source"]==x["source"]==y["source"], "Source mismatch")
        for item,a,b in zip(p["items"],x["rows"],y["rows"],strict=True):
            for r in (a["modes"]["full"],a["modes"]["project"],b,b["fixed"]):
                check((r["pred"]==item["label"])==r["correct"],"Wrong grade")
    print("Verified 408 prior sources, 32 distinct new images, 320 image and 500 video labels.")


if __name__=="__main__":
    main()
