"""Wear-order references from anonymous sensor features. No target time, stage, or wear."""
from itertools import combinations
from functools import lru_cache

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import rankdata
from sklearn.linear_model import Ridge


def sensor_summary(means,tensor):
    # Mean-force branch and a small set of physically interpretable order amplitudes.
    # These are computed from the measurement at the same cut, before any source fit.
    whole=tensor[:,:,:,-1].astype(float)
    level=whole[:,:,[0,1,3,6,9,12,49,52,55,58,61,64]].reshape(len(tensor),-1)
    return np.column_stack((means,np.sign(means)*np.log1p(abs(means)),level,np.exp(np.clip(level,-16,9))))


def ranks(a):
    return (rankdata(a,axis=0,method="average")-.5)/len(a)


def center_scale(a):
    lo,mid,hi=np.quantile(a,[.10,.5,.90],axis=0)
    return np.clip((a-mid)/np.maximum(hi-lo,1e-5),-4,4)


@lru_cache(maxsize=8)
def hinges(n):
    p=np.linspace(0.,1.,n)
    minimum=40
    knots=np.arange(minimum,n-minimum+1,4)
    pairs=np.asarray([(a,b) for a,b in combinations(range(len(knots)),2) if knots[b]-knots[a]>=minimum])
    design=np.column_stack((np.ones(n),p,np.maximum(p[:,None]-p[knots],0.)))
    idx=np.column_stack((np.zeros(len(pairs),int),np.ones(len(pairs),int),2+pairs))
    gram=design.T@design
    return design,idx,np.linalg.inv(gram[idx[:,:,None],idx[:,None,:]]),knots[pairs]/n


def landmarks(h,signals):
    # Place ties at the same mean value to make identical observable states exchangeable.
    order=np.argsort(h,kind="stable")
    u,start,count=np.unique(h[order],return_index=True,return_counts=True)
    x=np.repeat(np.add.reduceat(signals[order],start,axis=0)/count[:,None],count,axis=0)
    x=median_filter(x,size=(9,1),mode="nearest")
    design,idx,gi,knots=hinges(len(x))
    b=(design.T@x)[idx]
    explained=np.einsum("kif,kij,kjf->kf",b,gi,b,optimize=True)
    return knots[np.argmax(explained,axis=0)]


def reference(sx,tx,domains,labels,wear):
    """Fit order direction and proxy wear exclusively on the measured source cutter(s)."""
    source=[np.flatnonzero(domains==d) for d in np.unique(domains)]
    base=np.zeros_like(sx)
    rank=np.zeros_like(sx)
    signs=[]
    for idx in source:
        base[idx]=center_scale(sx[idx])
        rank[idx]=ranks(sx[idx])
        v=ranks(wear[idx])-.5
        r=rank[idx]-rank[idx].mean(0)
        signs.append((v@r)/np.maximum(np.linalg.norm(v)*np.linalg.norm(r,axis=0),1e-8))
    rho=np.array(signs)
    direction=np.sign(rho.mean(0))
    stable=np.maximum(np.min(rho*direction,axis=0),0.)**4
    if stable.sum()<1e-9:
        stable=np.mean(abs(rho),axis=0)**4+1e-6
    def order(r):
        return ranks(((r-.5)@(direction*stable))/stable.sum())
    hs=np.zeros(len(sx))
    for idx in source:
        hs[idx]=order(rank[idx])
    ht=order(ranks(tx))
    target=center_scale(tx)
    normwear=np.zeros(len(wear))
    for idx in source:
        a,b=np.quantile(wear[idx],[.01,.99])
        normwear[idx]=(wear[idx]-a)/max(b-a,1.)
    ridge=Ridge(alpha=20.,solver="svd").fit(base,normwear)
    def xy(a):
        return np.column_stack((a,ridge.predict(a)))
    own=np.array([[np.mean(labels[idx]<k) for k in (1,2)] for idx in source])
    measured=np.stack([landmarks(hs[idx],xy(base[idx])) for idx in source])
    estimated=landmarks(ht,xy(target))
    # Rank candidate response curves against source breakpoints. Pool the six best
    # per boundary; calibrate only their common signed bias on sources.
    errors=abs(measured-own[:,None,:]).mean(0)
    corrected=[]
    for j in range(2):
        idx=np.argsort(errors[:,j],kind="stable")[:6]
        shifts=estimated[idx,j]-(measured[:,idx,j]-own[:,None,j]).mean(0)
        corrected.append(np.median(shifts))
    constant=own.mean(0)
    proxy=estimated[-1]-(measured[:,-1]-own).mean(0)
    def valid(v):
        lo=np.clip(v[0],.065,.65)
        hi=np.clip(v[1],lo+.12,.935)
        return np.array([lo,hi])
    sig=valid(.5*proxy+.5*np.asarray(corrected))
    return dict(hs=hs,ht=ht,src=own,prior=constant,proxy=valid(proxy),
                signature=sig,source_rows=source)


def score_knots(h,scores):
    # One ordered pair of decision boundaries inferred only from target score evidence.
    order=np.argsort(h,kind="stable")
    s=scores[order]
    pref=np.vstack((np.zeros(3),np.cumsum(s,axis=0)))
    n=len(s)
    lo,hi=np.triu_indices(n+1,k=max(1,int(.10*n)))
    use=(lo>=int(.07*n))&(hi<=int(.94*n))
    lo,hi=lo[use],hi[use]
    utility=pref[lo,0]+pref[hi,1]-pref[lo,1]+pref[n,2]-pref[hi,2]
    j=np.argmax(utility)
    return np.array([lo[j],hi[j]])/n
