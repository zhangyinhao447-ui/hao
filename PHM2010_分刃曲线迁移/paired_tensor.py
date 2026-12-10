"""Identify a shared Tucker basis using reproducibility across interleaved measured revolutions."""
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from tooth_features import CACHE, ROOT, cycles, dump, sha


def describe(subset,center,scale):
    profile=np.median(subset,axis=0).transpose(1,0,2)
    points=np.linspace(0,47,22);left=points.astype(int);alpha=points-left
    vals=profile[:,:,left]*(1-alpha)+profile[:,:,np.minimum(left+1,47)]*alpha
    wave=np.arcsinh((vals-center[:,None,None])/scale).reshape(3,66)
    wave[:,-1]=np.arcsinh((np.mean(subset,axis=(0,1,3))-center)/scale)
    return wave


def prepare():
    X=np.load(CACHE/'waves.npy',mmap_mode='r');hz=np.load(ROOT/'frequency.npy');output=[]
    for raw,f in zip(X,hz):
        c=cycles(raw.astype(float),f);n=len(c);w=max(n//4,6);m=raw.mean(-1);sc=max(np.quantile(np.linalg.norm(c,axis=2),.95)*.08,.001)
        segments=[np.arange(i,i+w) for i in np.linspace(0,n-w,7).astype(int)]+[np.arange(n)]
        output.append([[describe(c[j[j%2==p]],m,sc) for j in segments] for p in (0,1)])
    v=np.array(output,dtype='float32').transpose(0,1,3,4,2).copy();assert v.shape==(945,2,3,66,8) and np.isfinite(v).all()
    dst=ROOT/'paired_tensor.npy';np.save(dst,v);dump(ROOT/'paired_tensor.json',dict(sha256=sha(dst),signals=sha(CACHE/'waves.npy'),code=sha(Path(__file__)),frequency=sha(ROOT/'frequency.npy'),shape=list(v.shape)))
    print('Two genuine rotation subsets per real cut',v.shape,flush=True)


def train(f,disagreement,y,ds,strength):
    from transfer_fix import multi_project,gram
    from common_phm import exp
    s,t=f.s.numpy(),f.t.numpy();bases=[np.asarray(a,dtype=float) for a in f.factors];domains=np.unique(ds)
    stage=np.stack([[s[(ds==d)&(y==k)].mean(0) for k in range(3)] for d in domains]);typical=stage.mean(0)
    contrast=typical[[0,1]]-typical[[1,2]]
    noise=disagreement.copy();noise[:,:,-1]*=f.preprocess['relative_scale'][None,:,None];noise/=f.preprocess['channel_scale'][None,:,None,None]
    axes=[];separation=[]
    for j,u in enumerate(bases,1):
        if u.shape[0]==u.shape[1]:axes.append(u);continue
        def covariance(z):return gram(multi_project(z,bases,skip=j),j)
        Zs=multi_project(s,bases,skip=j);sv=gram(Zs,j,f.weights);tv=covariance(t)
        signal=.8*u@u.T+.45*sv+.25*tv+strength*covariance(contrast)
        d0=stage-typical
        cost=np.eye(len(u))+.6*strength*covariance(noise[:len(s)])+.6*strength*covariance(noise[len(s):])
        if len(domains)>1:cost+=.75*strength*covariance(d0.reshape(-1,*s.shape[1:]))
        _,vec=eigh((signal+signal.T)*.5,(cost+cost.T)*.5);q=np.linalg.qr(vec[:,-u.shape[1]:])[0]
        a,_,b=np.linalg.svd(q.T@u,full_matrices=False);q=q@a@b;np.testing.assert_allclose(q.T@q,np.eye(q.shape[1]),atol=1e-5);axes.append(q)
    a=multi_project(s,axes).reshape(len(s),-1);b=multi_project(t,axes).reshape(len(t),-1)
    a,b,_=exp.weighted_scale(a,b,f.weights)
    return np.column_stack((f.mu,a)),np.column_stack((f.target_mu,b))


if __name__=='__main__':
    with threadpool_limits(limits=1):prepare()
