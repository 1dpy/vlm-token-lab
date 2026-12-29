"""Track local changes in scene coordinates using eight preview frames."""
import cv2
import numpy as np

WIDTH,HEIGHT = 128,80
FEATURES = ("peak","broad","white","halo","dark","stationary","gradient","range")


def shift(before,after):
    """Robust camera translation. Use forward/backward consistency to reject movers."""
    pts = cv2.goodFeaturesToTrack(before,80,.025,6,blockSize=5)
    if pts is None or len(pts)<6:
        return np.zeros(2),0.
    options = dict(winSize=(13,13),maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,12,.05))
    out,ok,_ = cv2.calcOpticalFlowPyrLK(before,after,pts,None,**options)
    back,ret,_ = cv2.calcOpticalFlowPyrLK(after,before,out,None,**options)
    valid = (ok[:,0]>0)&(ret[:,0]>0)&(np.linalg.norm((back-pts)[:,0],axis=1)<1.5)
    if valid.sum()<5:
        return np.zeros(2),0.
    move = (out-pts)[valid,0]
    median = np.median(move,axis=0)
    support = (np.linalg.norm(move-median,axis=1)<2).sum()/len(pts)
    if support<.2 or np.linalg.norm(median)>20:
        return np.zeros(2),0.
    return median.astype(float),float(support)


def track(frames):
    if len(frames)!=8:
        raise ValueError("Expected eight frames")
    images = [cv2.resize(np.asarray(f.convert("L")),(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
              for f in frames]
    offsets,quality = [np.zeros(2)],[]
    for first,second in zip(images,images[1:]):
        delta,q = shift(first,second)
        offsets.append(offsets[-1]+delta)
        quality.append(q)
    offsets = np.array(offsets)
    stack = []
    for image,(x,y) in zip(images,offsets):
        stack.append(cv2.warpAffine(image.astype(np.float32)/255,
            np.array([[1.,0.,-x],[0.,1.,-y]]),(WIDTH,HEIGHT),borderValue=-1))
    stack = np.stack(stack)
    mask = cv2.erode((np.min(stack,axis=0)>=0).astype(np.uint8),np.ones((7,7),np.uint8))>0
    coverage = float(mask.mean())
    if coverage<.45:
        mask = np.ones((HEIGHT,WIDTH),bool)
        offsets[:] = 0
        stack = np.stack(images).astype(np.float32)/255
        quality = [0.]*7
    # Find a small region that grows brighter relative to its own dark state.
    clean = np.maximum(stack,0)
    avg = np.stack([cv2.blur(x,(5,5)) for x in clean])
    lo,hi = avg.min(0),avg.max(0)
    swing = hi-lo
    light = np.maximum((hi-.70)/.30,0.)
    evidence = swing*light
    y,x = np.unravel_index(np.argmax(np.where(mask,evidence,-1)),hi.shape)
    curve = avg[:,y,x]
    on,off = int(curve.argmax()),int(curve.argmin())
    extent = np.stack([cv2.blur(x,(21,21)) for x in clean])
    white = (clean[:,mask]>.90).mean(axis=1)
    grad = [np.mean(np.abs(cv2.Laplacian(im,cv2.CV_32F))[mask]) for im in avg]
    values = [float(evidence[y,x]), float(np.ptp(clean[:,mask].mean(axis=1))),
              float(np.ptp(white)),float(extent[on,y,x]-extent[off,y,x]),
              float(np.mean(swing[mask])),float(np.mean(quality)),float(np.ptp(grad)),
              float(np.ptp(curve))]
    coords = ((offsets+np.array([x+.5,y+.5]))/[WIDTH,HEIGHT]).clip(0,1)
    return dict(features=values,points=coords.round(5).tolist(),curve=curve.round(5).tolist(),
                coverage=coverage,bright=on,dim=off)


def fit(x,y):
    """Eight-variable ridge logistic model with equal class weights, fixed penalty."""
    x = np.asarray(x,float)
    y = np.asarray(y,float)
    if x.shape!=(len(y),len(FEATURES)) or set(y)!={0.,1.} or not np.isfinite(x).all():
        raise ValueError("Invalid activation sample")
    mean,sd = x.mean(0),x.std(0).clip(min=1e-5)
    z = np.column_stack([((x-mean)/sd).clip(-3,3),np.ones(len(x))])
    w = np.zeros(z.shape[1])
    penalty = np.diag([6.]*len(FEATURES)+[0.])
    scale = np.where(y==1,.5/y.mean(),.5/(1-y.mean()))
    for _ in range(12):
        p = 1/(1+np.exp(-z@w))
        hessian = z.T@((scale*p*(1-p))[:,None]*z)+penalty
        w -= np.linalg.solve(hessian,z.T@(scale*(p-y))+penalty@w)
    return dict(mean=mean.tolist(),sd=sd.tolist(),coef=w.tolist())


def score(model,features):
    z = (np.asarray(features)-model["mean"])/model["sd"]
    val = float(np.r_[z.clip(-3,3),1.]@model["coef"])
    return float(1/(1+np.exp(-val)))
