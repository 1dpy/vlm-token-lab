"""Literal and close-match lookup in timed tracks; never uses visual embeddings."""
from bisect import bisect_left
from difflib import SequenceMatcher
import json
from pathlib import Path

from .library_captions import norm


def occurrence(needle, text):
    i=text.find(needle)
    if i>=0:
        return 1.,i,i+len(needle)
    # Permit a single recognition error in longer descriptions, never short keywords.
    n=len(needle)
    if n<5 or len(text)<n-1 or len(set(needle)&set(text))<max(2,len(set(needle))-1):
        return None
    split=n//2
    offsets=set()
    for anchor,pos in ((needle[:split],0),(needle[split:],split)):
        found=text.find(anchor)
        while found>=0:
            offsets.update(range(found-pos-1,found-pos+2))
            found=text.find(anchor,found+1)
    best=(.79,-1,-1)
    for a in sorted(offsets):
        for size in (n-1,n,n+1):
            if a<0 or a+size>len(text):
                continue
            part=text[a:a+size]
            score=SequenceMatcher(None,needle,part,autojunk=False).ratio()
            if score>best[0] and score*(n+size)>=2*(n-1):
                best=(score,a,a+size)
    return best if best[1]>=0 else None


def timing(row,i,end=False):
    a,b,_,marks=row
    if not marks:
        return b if end else a
    if end:
        return min(b,marks[min(len(marks)-1,i-1)]+.45)
    return marks[min(i,len(marks)-1)]


def matches(rows,needle):
    normalized=[norm(x[2]) for x in rows]
    for i,row in enumerate(rows):
        if not normalized[i]:
            continue
        line=normalized[i]
        j=i
        # Also check a sentence split over adjacent cues in the same track.
        while j+1<len(rows) and j-i<3 and line.find(needle)<0 and len(line)-len(normalized[i])<len(needle):
            if not -.35<=rows[j+1][0]-rows[j][1]<=1.25:
                break
            line+=normalized[j+1]
            j+=1
        hit=occurrence(needle,line)
        if not hit or hit[1]>=len(normalized[i]):
            continue
        score,a,b=hit
        start=timing(row,a)
        k=i
        while k<j and b>len(normalized[k]):
            b-=len(normalized[k])
            k+=1
        end=timing(rows[k],b,True)
        excerpt=" ".join(r[2] for r in rows[i:k+1])
        yield score,start,end,excerpt


def search(index,query,key="",channel="words"):
    needle=norm(query)
    if not needle:
        return []
    output=[]
    with index.db() as db:
        for src,root,length in db.execute("SELECT id,root,duration FROM sources WHERE kind='video'"):
            if key and key!=src:
                continue
            found=[]
            for kind,payload in db.execute("SELECT kind,payload FROM tracks WHERE src=? AND count>0",(src,)):
                if channel=="speech" and kind!="speech" or channel=="captions" and kind=="speech":
                    continue
                for label,rows in json.loads(payload).items():
                    for score,point,end,excerpt in matches(rows,needle):
                        if point<length and end>0:
                            found.append((score,kind,label,max(0.,point),min(end,length),excerpt))
            if not found:
                continue
            ids,times=zip(*db.execute("SELECT id,sec FROM samples WHERE src=? ORDER BY sec",(src,)))
            accepted=[]
            for score,kind,label,point,end,excerpt in sorted(found,
                    key=lambda v:(-v[0],v[1]!="captions",v[3])):
                if any(abs(point-a)<.8 or min(b,end)-max(a,point)>.6*min(end-point,b-a)
                       for a,b in accepted):
                    continue
                accepted.append((point,end))
                i=min(len(ids)-1,bisect_left(times,point))
                if i and abs(times[i-1]-point)<abs(times[i]-point):
                    i-=1
                title=Path(root).name
                output.append((score,dict(id=ids[i],src=src,kind="video",name=title,title=title,
                          point=round(point,3),start=round(max(0,point-.65),3),
                          end=round(min(length,end+.8),3),duration=length,
                          text=excerpt,label=label,exact=score==1.,matchEnd=round(end,3))))
                if len(accepted)>=120:
                    break
    output.sort(key=lambda pair:(-pair[0],pair[1]["name"],pair[1]["point"]))
    return [item for _,item in output]
