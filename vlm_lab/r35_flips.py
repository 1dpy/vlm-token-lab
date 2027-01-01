"""Descriptive audit of changed answers after confirmation. No selection or routing."""
import argparse
from .r35_results import PUBLIC, STUDY, check, load, dump, verify


def audit(build=False):
    result = verify()
    src = load(PUBLIC/'inputs.json')['rows']
    scores = load(STUDY/'confirm.json')
    rows = []
    for i, r in enumerate(scores):
        x = src[i//2]['sources'][i%2]
        ok = {k:int(v['z'][1]>v['z'][0])==x['y'] for k,v in r['scores'].items()}
        if ok['candidate']==ok['r34']:
            continue
        rows.append(dict(number=i+1, group=src[i//2]['group'], correct=ok,
                         swaps=len(set(r['scores']['candidate']['idx'])-set(r['scores']['r34']['idx']))))
    breakdown = {}
    for name,good in [('fixed',True), ('broken',False)]:
        part = [r for r in rows if r['correct']['candidate']==good]
        check(len(part)==result['scores']['delta']['candidate-r34'][name],'Bad transition count')
        breakdown[name] = dict(total=len(part),
                               same_as_drop=sum(r['correct']['drop']==good for r in part),
                               same_as_full=sum(r['correct']['full']==good for r in part))
    data = dict(breakdown=breakdown, rows=rows)
    p = STUDY/'flips.json'
    if build and not p.exists():
        dump(p,data)
    check(data==load(p),'Changed transition audit')
    return breakdown


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    print(audit(parser.parse_args().build))
