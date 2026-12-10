"""Measure multiscale local waveform motifs; choose their 65 coordinates on real sources only."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from tooth_features import CACHE,ROOT,sha,dump

DILATIONS=(1,3,7,16,35,61)
TAPS=((0,1,2),(1,4,7),(3,4,5),(0,4,8),(1,2,7),(1,5,8))


def summaries(v):
    # Seven overlapping 1024-point intervals and one full 4096-point interval.
    integ=np.pad(np.cumsum(v,axis=-1,dtype=float),((0,0),(0,0),(1,0)))
    i=np.arange(7)*512
    return np.concatenate(((integ[...,i+1024]-integ[...,i])/1024,integ[...,[-1]]/4096),axis=-1)


def response(w):
    w=w-w.mean(-1,keepdims=True);scale=np.maximum(np.sqrt((w*w).mean(-1,keepdims=True)),1e-6);out=[]
    for d in DILATIONS:
        padded=np.pad(w,((0,0),(0,0),(4*d,4*d)),mode='reflect');v=[padded[...,j*d:j*d+w.shape[-1]] for j in range(9)]
        total=sum(v)
        for tap in TAPS:
            x=(3*sum(v[j] for j in tap)-total)/np.sqrt(18.)
            sd=np.maximum(np.sqrt((x*x).mean(-1,keepdims=True)),1e-6);u=x/sd
            dx=np.diff(u,axis=-1,prepend=u[...,:1]);binary=u>.8
            out.extend([np.log(np.maximum(summaries(abs(x)),1e-7)),summaries(x>.65*scale),summaries(x<-.65*scale),
                        summaries(abs(u)>2),summaries(np.clip(u**3,-15,15)),summaries(abs(dx)),
                        summaries(binary&np.roll(binary,2,axis=-1))])
    return np.stack(out,axis=2).astype('float32')


def prepare():
    waves=np.load(CACHE/'waves.npy',mmap_mode='r');z=np.concatenate([response(waves[i:i+16].astype('float32')) for i in range(0,len(waves),16)])
    assert z.shape==(945,3,len(DILATIONS)*len(TAPS)*7,8) and np.isfinite(z).all()
    np.save(ROOT/'local_responses.npy',z);dump(ROOT/'responses.json',dict(code=sha(Path(__file__)),waves=sha(CACHE/'waves.npy'),features=sha(ROOT/'local_responses.npy'),dilations=DILATIONS,taps=TAPS,shape=list(z.shape)))
    print('Measured local convolution descriptors',z.shape)


def select(raw,legacy,ids,y,d):
    # Same descriptor indices for all axes, so each Tucker mode keeps its physical meaning.
    a=raw[ids].mean(-1).astype(float);groups=np.unique(d);effects=[];centers=[]
    for g in groups:
        e=a[d==g];c=y[d==g];mean=np.stack([e[c==k].mean(0) for k in range(3)]);var=np.stack([e[c==k].var(0) for k in range(3)]).mean(0)
        floor=.015*np.maximum(np.sqrt(e.var(0)),.001);effects.append(np.diff(mean,axis=0)/np.maximum(np.sqrt(var),floor));centers.append(mean)
    dif=np.stack(effects);sign=np.sign(dif.mean(0));agree=np.maximum((dif*sign).min(0),0.)
    relevance=np.mean(np.max(agree,axis=1),axis=0)
    # Reject near duplicates in real source observations, then fill the prescribed rank input budget.
    centered=a-a.mean(0);v=centered.transpose(0,1,2).reshape(-1,a.shape[2]);v/=np.maximum(np.linalg.norm(v,axis=0),1e-8);corr=abs(v.T@v)
    kept=[];order=np.argsort(-relevance,kind='stable')
    for limit in (.9,.97,1.01):
        for j in order:
            if j not in kept and (not kept or corr[j,kept].max()<limit):kept.append(int(j))
            if len(kept)==65:break
        if len(kept)==65:break
    data=raw[:,:,kept].copy();train=data[ids];mid=train.mean((0,3));scale=np.maximum(train.std((0,3)),.015*np.maximum(abs(mid),1e-3))
    data=np.clip((data-mid[None,:,:,None])/scale[None,:,:,None],-8,8)
    return np.concatenate((data,legacy[:,:,-1:,:]),axis=2).astype('float32'),kept


if __name__=='__main__':
    with threadpool_limits(limits=1):prepare()
