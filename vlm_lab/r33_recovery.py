"""Descriptive only: split changed answers by full-model correctness."""
import argparse
from .r33_results import PUBLIC,unpack,check,dump,load


def partition(y,p):
    full=p['full']==y
    drop=p['drop']==y
    out={}
    for a,b,name in [(True,False,'lost_on_drop'),(False,False,'both_wrong'),
                     (True,True,'both_correct'),(False,True,'gained_on_drop')]:
        mask=(full==a)&(drop==b)
        out[name]=dict(n=int(mask.sum()),**{k:int((p[k][mask]==y[mask]).sum())
                       for k in ('uniform','mean','selective')})
    check(sum(row['n'] for row in out.values())==y.size,'Strata')
    return out


def verify(build=False):
    y,g,p,_=unpack('confirm')
    r=partition(y,p)
    d=load(PUBLIC/'summary.json')['confirm']['delta']['selective-drop']
    check(r['lost_on_drop']['selective']+r['both_wrong']['selective']==d['fixed'],'Fix attribution')
    check(sum(r[k]['n']-r[k]['selective'] for k in ('both_correct','gained_on_drop'))==d['broken'],'Harm attribution')
    path=PUBLIC/'recovery.json'
    if build and not path.exists():
        dump(path,r)
    check(r==load(path),'Changed partition')
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    print(verify(parser.parse_args().build))
