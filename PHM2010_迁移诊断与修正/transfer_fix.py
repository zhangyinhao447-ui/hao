"""Anchored shared Tucker and ordinally checked stage alignment, with unchanged final SVMs."""
import numpy as np
from common_phm import exp, four
from ordinal import score_knots


def coordinates(mu,tensor,tr,te,y,domains,rank,amount):
    if not amount:
        return exp.tensors_for_fold(mu,tensor,tr,te,y,domains,rank)
    order=np.r_[tr,te]
    n=len(tr)
    tools=[np.flatnonzero(domains==k) for k in np.unique(domains)]
    def correct(data, axes, expand):
        stats=[np.quantile(data[i],[.1,.5,.9],axis=axes) for i in tools+[np.arange(n,len(order))]]
        mid=np.mean([a[1] for a in stats[:-1]],axis=0)
        span=np.mean([a[2]-a[0] for a in stats[:-1]],axis=0)
        adjusted=np.empty_like(data)
        for i,a in zip(tools+[np.arange(n,len(order))],stats):
            factor=np.clip((span+1e-6)/(a[2]-a[0]+1e-6),.5,2.)
            offset=mid-a[1]
            if expand:
                factor,offset,m=(v[...,None] for v in (factor,offset,a[1]))
            else:
                m=a[1]
            adjusted[i]=data[i]+amount*((data[i]-m)*(factor-1.)+offset)
        return adjusted
    mm=correct(mu[order],0,False)
    tt=correct(tensor[order],(0,3),True)
    return exp.tensors_for_fold(mm,tt,np.arange(n),np.arange(n,len(order)),y,domains,rank)


def multi_project(z,bases,skip=-1):
    for axis,b in enumerate(bases,1):
        if axis!=skip:
            z=np.moveaxis(np.moveaxis(z,axis,-1)@b,-1,axis)
    return z


def gram(z,mode,weights=None):
    if weights is not None:
        z=z*np.sqrt(weights[:,None,None,None])
    a=np.moveaxis(z,mode,0).reshape(z.shape[mode],-1)
    cov=a@a.T
    return cov/max(float(np.linalg.eigvalsh(cov)[-1]),1e-9)


def shared(f,y,domains,picks=None):
    """One common basis per mode. Source subspace is an explicit regularization centre."""
    s,t=f.s.numpy(),f.t.numpy()
    initial=[np.asarray(u,dtype=np.float32) for u in f.factors]
    groups=np.unique(domains)
    centers=np.stack([np.mean([s[(domains==d)&(y==k)].mean(0) for d in groups],axis=0) for k in range(3)])
    contrast=centers[[0,0,1]]-centers[[1,2,2]]
    offsets=[]
    if picks is not None:
        ids,classes,conf=picks
        for k in range(3):
            mask=classes==k
            if mask.sum()>=6:
                offsets.append(centers[k]-np.average(t[ids[mask]],weights=conf[mask],axis=0))
    learned=[]
    for mode,u in enumerate(initial,1):
        if u.shape[0]==u.shape[1]:
            learned.append(u)
            continue
        a,b=(multi_project(z,initial,skip=mode) for z in (s,t))
        cov=(gram(a,mode,f.weights)+gram(b,mode))*.5
        contrast_cov=gram(multi_project(contrast,initial,skip=mode),mode)
        matrix=u@u.T+.55*cov+.25*contrast_cov
        if offsets:
            diff=multi_project(np.array(offsets),initial,skip=mode)
            matrix-=.20*gram(diff,mode)
        values,vectors=np.linalg.eigh(matrix)
        q=vectors[:,-u.shape[1]:]
        a0,_,b0=np.linalg.svd(q.T@u,full_matrices=False)
        q=q@a0@b0
        np.testing.assert_allclose(q.T@q,np.eye(q.shape[1]),rtol=2e-5,atol=2e-5)
        learned.append(q)
    a=multi_project(s,learned).reshape(len(s),-1).astype(float)
    b=multi_project(t,learned).reshape(len(t),-1).astype(float)
    sc,tc,_=exp.weighted_scale(a,b,f.weights)
    drift=[float(np.linalg.norm(b@b.T-u@u.T,"fro")/np.sqrt(2*u.shape[1])) for b,u in zip(learned,initial)]
    return np.column_stack((f.mu,sc)),np.column_stack((f.target_mu,tc)),drift


def teacher(x,v,y,domains,keys,weight):
    scores=exp.readout(x,v,y,keys)
    logits=exp.fuse(scores,weight)
    ids,classes,conf=exp.screen(x,v,y,scores,.5)
    support=np.ones(len(ids),bool)
    if len(np.unique(domains))>1:
        for d in np.unique(domains):
            take=domains==d
            single=exp.fuse(exp.readout(x[take],v,y[take],keys),weight).argmax(1)
            support&=single[ids]==classes
    return logits,(ids[support],classes[support],conf[support])


def endpoints(ref,logits,mode):
    if mode=="score":
        return score_knots(ref["ht"],logits)
    if mode=="prior":
        return ref["prior"]
    if mode=="shape":
        return ref["signature"]
    if mode=="wear":
        return ref["proxy"]
    raise ValueError(mode)


def screen(picks,h,bounds):
    ids,classes,conf=picks
    inside=np.min(abs(h[ids,None]-bounds),axis=1)>=.04
    keep=inside&(np.digitize(h[ids],bounds)==classes)
    return ids[keep],classes[keep],conf[keep]


def curve_mean(x,h,query):
    # A Gaussian local mean avoids discontinuities at stage boundaries.
    kernel=np.exp(-.5*((query[:,None]-h[None,:])/.065)**2)
    return kernel@x/np.maximum(kernel.sum(1,keepdims=True),1e-9)


def transport(x,v,ref,bounds,amount):
    aligned=x.copy()
    if amount:
        for i,idx in enumerate(ref["source_rows"]):
            h=ref["hs"][idx]
            to=np.interp(h,np.r_[0,ref["src"][i],1],np.r_[0,bounds,1])
            shift=curve_mean(v,ref["ht"],to)-curve_mean(x[idx],h,h)
            # A per-coordinate guard limits extrapolation far outside observed forces/cores.
            cap=np.maximum(np.quantile(x[idx],.95,axis=0)-np.quantile(x[idx],.05,axis=0),.1)
            aligned[idx]+=amount*np.clip(shift,-cap,cap)
    return aligned
