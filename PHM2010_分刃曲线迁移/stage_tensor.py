"""Wear-supervised shared Tucker basis and joint estimation of target shift and phase proportions."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import curve_evidence as ce
from ordinal import ranks
from transfer_fix import gram, multi_project
from common_phm import exp


def coordinates(f,src):
    s,t=f.s.numpy(),f.t.numpy();init=[np.asarray(u,np.float32) for u in f.factors]
    patterns=[];tools=src.tool.to_numpy();y=src.stage_code.to_numpy();wear=src.wear.to_numpy()
    for d in sorted(set(tools)):
        ids=np.flatnonzero(tools==d);ids=ids[np.argsort(src.run.to_numpy()[ids])];z=s[ids];ng=len(z)
        w=wear[ids];r=np.linspace(0,1,ng);Q=np.linalg.qr(np.column_stack((np.ones(ng),r)))[0]
        smooth=gaussian_filter1d(w,3.,mode='nearest');rate=np.gradient(smooth)
        v=np.column_stack((np.eye(3)[y[ids]][:,[0,2]],w,w-Q@(Q.T@w),rate,
                          np.sort(src.iloc[ids][['flute_1','flute_2','flute_3']].to_numpy(),axis=1)))
        v=(v-v.mean(0))/np.maximum(v.std(0),1e-6)
        # One supervised tensor per measured response, each domain equally weighted.
        patterns.append((v.T@z.reshape(ng,-1)/ng).reshape(len(v.T),*s.shape[1:]).astype('float32'))
    mean=np.mean(patterns,axis=0);axes=[]
    for mode,u in enumerate(init,1):
        if u.shape[0]==u.shape[1]:axes.append(u);continue
        shared=gram(multi_project(mean,init,skip=mode),mode)
        a=multi_project(s,init,skip=mode);b=multi_project(t,init,skip=mode)
        matrix=.65*(u@u.T)+.27*(gram(a,mode,f.weights)+gram(b,mode))/2+1.5*shared
        if len(patterns)>1:
            variation=np.concatenate([v-mean for v in patterns]);matrix-=.25*gram(multi_project(variation,init,skip=mode),mode)
        _,vec=np.linalg.eigh(matrix);q=vec[:,-u.shape[1]:];l,_,r=np.linalg.svd(q.T@u,full_matrices=False);q=q@l@r
        np.testing.assert_allclose(q.T@q,np.eye(q.shape[1]),atol=1e-5);axes.append(q)
    x=multi_project(s,axes).reshape(len(s),-1).astype(float);v=multi_project(t,axes).reshape(len(t),-1).astype(float)
    x,v,_=exp.weighted_scale(x,v,f.weights)
    return np.column_stack((f.mu,x)),np.column_stack((f.target_mu,v)),[float(np.linalg.norm(q@q.T-u@u.T)) for q,u in zip(axes,init)]


def canonical(data,h,n=54):
    # Unlabelled rank, never actual target chronology. Identical rank ties are exchangeable.
    order=np.argsort(h,kind='stable');z=data[order];hh=h[order]
    u,ii,ct=np.unique(hh,return_index=True,return_counts=True);z=np.add.reduceat(z,ii,axis=0)/ct[:,None]
    grid=(np.arange(n)+.5)/n
    kd=np.exp(-.5*((grid[:,None]-u[None,:])/.022)**2)*ct[None,:]
    return kd@z/np.maximum(kd.sum(1,keepdims=True),1e-8)


def source_template(data,h,y):
    # Estimate p(feature | stage, within-stage position) without assuming any target stage proportions.
    templates=[];visibility=[]
    for k in range(3):
        mask=y==k;H=ranks(h[mask]);z=data[mask];templates.append(canonical(z,H,18))
        center=np.median(z,axis=0);visibility.append(np.median(abs(z-center),axis=0))
    return np.stack(templates),np.mean(visibility,axis=0)


def template_bounds(source,target,hs,ht,ys):
    n=54;grid=(np.arange(n)+.5)/n
    center=np.vstack(source);lo,md,hi=np.quantile(center,[.15,.5,.85],axis=0)
    scale=np.maximum(hi-lo,np.maximum(abs(md)*.01,1e-5))
    A=[np.clip((v-md)/scale,-6,6) for v in source];B=np.clip((target-md)/scale,-6,6)
    tuples=[source_template(z,h,y) for z,h,y in zip(A,hs,ys)]
    ts=np.stack([u for u,_ in tuples]);noise=np.mean([v for _,v in tuples],axis=0)
    q=ts.mean(2);contrasts=q-q.mean(1,keepdims=True)
    shared=np.square(contrasts.mean(0)).sum(0);spread=np.mean((contrasts-contrasts.mean(0))**2,axis=(0,1))
    rel=np.clip(shared/(.15+spread+noise**2),.001,8.)
    keep=np.argsort(rel,kind='stable')[-min(32,len(rel)):];weight=rel[keep];weight/=weight.sum()
    curves=ts[:,:,:,keep];obs=canonical(B[:,keep],ht,n);bounds=ce.geometry(len(ht))[-1]
    outputs={};totals={k:[] for k in ('fixed','shift','gain')}
    for tmpl in curves:
        costs={k:[] for k in totals}
        for seq in np.array_split(bounds,20):
            l,u=seq[:,0,None],seq[:,1,None];stage=(grid>=l).astype(int)+(grid>=u).astype(int)
            phase=np.where(stage==0,grid/l,np.where(stage==1,(grid-l)/(u-l),(grid-u)/(1-u)))
            pos=np.clip(phase*18-.5,0,17);i=pos.astype(int);j=np.minimum(i+1,17);f=(pos-i)[...,None]
            expected=tmpl[stage,i]*(1-f)+tmpl[stage,j]*f
            e0=expected.mean(1,keepdims=True);t0=obs.mean(0);dx=expected-e0;dy=obs-t0
            gains=np.clip((np.mean(dx*dy,axis=1,keepdims=True)+.03)/(np.mean(dx*dx,axis=1,keepdims=True)+.03),.35,2.8)
            estimates={'fixed':expected,'shift':expected+.80*(t0-e0), 'gain':dx*gains+t0}
            for k,val in estimates.items():
                delta=(val-obs)/(.18+noise[keep])
                # Heavy-tailed emissions reduce the influence of isolated chatter bursts.
                loss=np.log1p(delta**2).mean(1)@weight
                if k=='gain':loss+=.015*((np.log(gains[:,0])**2)@weight)
                costs[k].extend(loss)
        for k in totals:totals[k].append(np.asarray(costs[k]))
    for k,values in totals.items():
        values=np.stack(values);a=values.mean(0);outputs[k]=bounds[np.argmin(a)]
    return outputs


def noise_breaks(source,target,hs,ht,ys):
    # A separate observable: within-cut tooth modulation may change in dispersion.
    # Choose stable channels on source boundaries before computing target change points.
    bounds=ce.geometry(len(ht))[-1];idx=np.rint(bounds*len(ht)).astype(int)
    def score(v,h):
        ii=np.argsort(h,kind='stable');v=v[ii].astype(float);v=(v-np.median(v,0))/np.maximum(np.quantile(v,.85,axis=0)-np.quantile(v,.15,axis=0),1e-5)
        v=np.clip(v,-4,4);smooth=gaussian_filter1d(v,9,axis=0,mode='nearest');res=(v-smooth)**2
        cumulative=np.vstack((np.zeros(v.shape[1]),res.cumsum(0)));n=len(v);l,u=idx.T
        out=np.zeros((len(l),v.shape[1]))
        for a,b in ((np.zeros(len(l),int),l),(l,u),(u,np.full(len(l),n,int))):
            width=(b-a)[:,None];out-=width*np.log(.012+(cumulative[b]-cumulative[a])/width)
        return (out-out.mean(0))/np.maximum(out.std(0),1.)
    risks=[]
    for v,h,y in zip(source,hs,ys):
        sf=score(v,h);cuts=bounds[np.argmax(sf,axis=0)];truth=np.array([(y<k).mean() for k in (1,2)])
        risks.append(abs(cuts-truth))
    risk=np.max(risks,axis=0);sf=score(target,ht);result=[]
    for j in range(2):
        weight=np.exp(-(risk[:,j]-risk[:,j].min())/.025);weight/=weight.sum()
        result.append(bounds[np.argmax(sf@weight),j])
    lo,hi=result;lo=min(lo,hi-40/315);return np.array([max(lo,40/315),max(hi,80/315)])
