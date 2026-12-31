"""Secondary timing checks. Do not filter slow images or alter adoption."""
import argparse
import numpy as np
from .r34_results import PUBLIC,check,load,dump,pair_saving,METHODS


def verify(build=False):
    t=load(PUBLIC/'times.json')
    a=np.asarray([[r['ms'][k] for k in METHODS] for r in t])
    check(a.shape==(48,4,3),'Timing grid')
    def compare(b):
        return pair_saving(b[:,3],b[:,2])
    median=np.median(a,axis=2)
    result=dict(halves=[compare(median[:24]),compare(median[24:])],
                rounds=[compare(a[:,:,i]) for i in range(3)])
    file=PUBLIC/'stability.json'
    if build and not file.exists():
        dump(file,result)
    check(result==load(file),'Secondary comparison')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    print(verify(parser.parse_args().build))
