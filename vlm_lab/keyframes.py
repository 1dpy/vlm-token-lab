"""Content-aware frame selection for the local chat, independent of the benchmark."""
import numpy as np
from .studio_io import InvalidMedia, MAX_SECONDS

MIN_FRAMES, MAX_FRAMES = 4, 16


def fingerprint(frame):
    """Area average into 24 x 16 RGB cells. Keep no full-resolution scan buffer."""
    small=frame.reformat(width=96,height=64,format="rgb24",interpolation="AREA").to_ndarray()
    return small.reshape(16,4,24,4,3).mean((1,3)).round().astype(np.uint8)


def differences(cells):
    # Global appearance plus the most active 2% of cells. A small new object
    # can be important even when the background stays completely stationary.
    d=np.abs(np.diff(cells.astype(np.float32),axis=0)).mean(-1).reshape(len(cells)-1,-1)/255.
    k=max(1,d.shape[1]//50)
    local=np.partition(d,-k,axis=1)[:,-k:].mean(1)
    return np.r_[0.,.60*d.mean(1)+.40*local]


def select(stamps, features):
    times=np.asarray(stamps,dtype=np.float64)
    n=len(times)
    if n<MIN_FRAMES or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise InvalidMedia("视频至少需要 4 帧，且时间戳需递增。")
    times=times-times[0]
    if times[-1]>MAX_SECONDS+.001 or n!=len(features):
        raise InvalidMedia("请使用时间戳有效的 60 秒内视频。")
    cells=np.asarray(features)
    change=differences(cells)
    median=np.median(change[1:])
    mad=np.median(np.abs(change[1:]-median))
    threshold=max(.055,median+4*mad)
    peaks=np.flatnonzero((change>=threshold)&(change>=np.roll(change,1))&
                         (change>=np.roll(change,-1)))
    # Suppress repeated peaks but retain the onset of even a one-frame event.
    events=[]
    for j in sorted(peaks,key=lambda i:(-change[i],i)):
        # Compression noise can make the return to the background stronger
        # than the appearance itself. Prefer the onset among near-equal peaks.
        begin=max(1,int(np.searchsorted(times,times[j]-.22)))
        candidates=np.flatnonzero(change[begin:j+1]>=max(threshold,.90*change[j]))
        start=begin+int(candidates[0]) if len(candidates) else int(j)
        if all(abs(times[start]-times[p])>=.22 for p in events):
            events.append(start)
        if len(events)>=8:
            break
    # Sample activity at about 5 Hz so that re-encoding at a higher frame
    # rate does not by itself multiply the budget.
    sample=np.unique(np.searchsorted(times,np.arange(0,times[-1],.2)).clip(0,n-1))
    sample=np.unique(np.r_[sample,n-1])
    motion=float(np.clip((differences(cells[sample])[1:]-.012)/.12,0.,1.).mean())
    extra=min(6,int(np.ceil(motion*min(6.,1+times[-1]/5)))+len(events))
    count=min(MAX_FRAMES,MIN_FRAMES+2*extra,n//2*2)
    chosen={0:"起点",n-1:"终点"}
    # Add strong changes first. Prefer the first frame of the new scene,
    # then one more frame from it before the next strong change.
    for p in events:
        if len(chosen)<count and p not in chosen:
            chosen[p]="画面突变"
    for p in events:
        if len(chosen)>=count:
            break
        j=p+1
        if j<n-1 and j not in chosen and change[j]<threshold:
            chosen[j]="变化后"
    # Weighted farthest sampling covers the unsampled parts of the timeline.
    motion_axis=np.cumsum(np.maximum(0.,change-.012))
    if motion_axis[-1]:
        motion_axis/=motion_axis[-1]
    timeline=times/times[-1]
    while len(chosen)<count:
        keep=np.array(list(chosen))
        gap=np.abs(timeline[:,None]-timeline[keep]).min(1)
        distance=np.abs(motion_axis[:,None]-motion_axis[keep]).min(1)
        value=.66*gap+.24*distance+.10*np.minimum(change/.14,1.)*np.minimum(1.,gap*count)
        value[keep]=-1
        j=int(np.argmax(value))
        chosen[j]="运动变化" if distance[j]>gap[j] else "时段覆盖"
    indices=sorted(chosen)
    return indices,times[indices].tolist(),dict(
        total=n, duration=round(float(times[-1]),4), indices=indices,
        reasons=[chosen[i] for i in indices], motion=round(motion,4),
        changes=[round(float(change[i]),4) for i in indices], peaks=len(events))
