"""Target-conditioned motion readout. No box, answer, source ID or sibling clip at inference."""
import re
import numpy as np
import torch
from torch.nn import functional as F

# Coordinates refer to the square padded inputs to the video encoder.
CENTERS=(np.arange(8)+.5)/8
XY=np.stack(np.meshgrid(CENTERS,CENTERS),-1).reshape(64,2)
DIST=((XY[:,None,:]-XY[None,:,:])**2 @ np.array([4.,1.]))
TAU=.09
SCALE=24.


def parse(stem,options):
    words=set(re.findall('[a-z]+',stem.lower()))
    people=bool(words&{'person','man','woman','individual','subject','pedestrian'})
    objects=bool(words&{'cup','bottle','book','ball','box','object','item'})
    if people==objects or len(options)!=3:
        raise ValueError('Expected one target and three horizontal directions')
    order=[]
    for opt in options:
        s=opt.lower()
        signs=[bool(re.search(r'\bleft(?:ward|wards)?\b',s)),bool(re.search(r'\bright(?:ward|wards)?\b',s)),
               bool(re.search(r'\b(same|unchanged|stationary|still|no|none|neither)\b',s))]
        if sum(signs)!=1:
            raise ValueError('Ambiguous option')
        order.append(signs.index(True))
    if sorted(order)!=[0,1,2]:
        raise ValueError('One option per direction')
    return int(objects),order


def geometry(shape):
    h,w=shape
    ratio=np.array([w,h])/max(w,h)
    return (XY-.5)/ratio+.5


def receivers(mask):
    # Deletion removes vector features. Aggregate their target probabilities
    # at retained locations, without storing discarded spatial moments.
    if mask.shape[-1]!=64 or not mask.any(axis=-1).all():
        raise ValueError('Missing frame anchors')
    return np.where(mask[...,None,:],DIST,np.inf).argmin(-1)


def direction(delta):
    return SCALE*torch.stack([-delta-TAU,delta-TAU,torch.zeros_like(delta)],-1)


def evidence(v,mask,shape,vector,mode):
    # The leading dimensions are first/last frame and 8x8 spatial cell.
    a=F.normalize(torch.as_tensor(v,dtype=torch.float32),dim=-1)*v.shape[-1]**.5
    raw=a@torch.as_tensor(vector,dtype=a.dtype)
    if mode=='kept':
        raw=raw.masked_fill(~torch.as_tensor(mask),-torch.inf)
    mass=raw.softmax(-1)
    if mode!='dense':
        to=torch.from_numpy(receivers(mask))
        mass=torch.zeros_like(mass).scatter_add_(-1,to,mass)
    coord=mass@torch.as_tensor(geometry(shape),dtype=mass.dtype)
    return coord.numpy(),mass.numpy()


def classify(v,mask,shape,stem,options,base,params,mode='fused'):
    family,order=parse(stem,options)
    weight=params[mode if mode in ('plain','kept') else 'fused'][family]
    coord,mass=evidence(v,mask,shape,weight,mode)
    dx=float(coord[1,0]-coord[0,0])
    prior=np.asarray(base,dtype=float)
    result=direction(torch.tensor(dx)).numpy()[order]+.25*np.tanh(prior-prior.mean())
    return result,coord,mass


def fit(x,mask,xy,truth,y,mode):
    """Train one shared spatial scorer per target family on whole triples."""
    a=F.normalize(torch.as_tensor(x,dtype=torch.float32),dim=-1)*x.shape[-1]**.5
    pts=torch.as_tensor(xy,dtype=torch.float32)
    truth=torch.as_tensor(truth,dtype=torch.float32)
    ids=torch.from_numpy(receivers(mask))
    xx=pts[:,None,None,:,0].expand_as(ids).gather(-1,ids)
    spatial=-((pts[:,None,None,:,:]-truth[:,:,:,None,:])**2).sum(-1)/(.12**2*2)
    m=torch.from_numpy(mask)
    if mode=='kept':
        spatial=spatial.masked_fill(~m,-1e6)
    target=spatial.softmax(-1)
    y=torch.as_tensor(y).long()
    w=torch.zeros(a.shape[-1],requires_grad=True)
    opt=torch.optim.Adam([w],lr=.008)
    # Fixed full-batch schedule. No test or development label enters this function.
    for _ in range(96):
        l=a@w
        if mode=='kept':
            l=l.masked_fill(~m,-1e6)
        loc=-(target*l.log_softmax(-1)).sum(-1).mean()
        centers=(l.softmax(-1)*xx).sum(-1)
        delta=centers[...,1]-centers[...,0]
        ans=F.cross_entropy(direction(delta).flatten(0,1),y.flatten())
        ordered=delta.gather(1,y.argsort(1)[:,[0,2,1]])
        pair=F.softplus(12*(.12-torch.diff(ordered,dim=1))).mean()
        loss=loc+ans+.02*w.square().sum()
        if mode!='plain':
            loss=loss+pair
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach().numpy(),round(float(loss.detach()),6)
