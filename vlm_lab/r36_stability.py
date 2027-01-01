"""Post-hoc timing diagnostic only. Preserve all rows and the frozen decision."""
import argparse
from statistics import median
from .r36_results import PUBLIC, TIMED, load, dump, check


def block(rows):
    def sample(k):
        return [median(x['ms'][k]) for x in rows]
    full = sample('full')
    return dict(n=len(rows),ms={m:median(sample(m)) for m in TIMED},
                savings={m:median([100*(1-v/b) for v,b in zip(sample(m),full,strict=True)])
                         for m in ('r34','axis')})


def review(build=False):
    rows = load(PUBLIC/'times.json')
    check(len(rows)==48,'Missing timing data')
    result = dict(first=block(rows[:24]),last=block(rows[24:]))
    fresh = block(rows)
    original = load(PUBLIC/'summary.json')['speed']
    for k,v in fresh['savings'].items():
        check(abs(original['delta'][k+'-full']['pct']-v)<1e-8,'Timing drift')
    path=PUBLIC/'stability.json'
    if build and not path.exists():
        dump(path,result)
    check(load(path)==result,'Changed stability summary')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    print(review(parser.parse_args().build))
