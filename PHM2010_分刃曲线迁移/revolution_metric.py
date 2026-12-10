"""Length of a force-state trajectory in units of observed revolution-to-revolution scatter."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
from tooth_features import CACHE, ROOT, sha, dump, cycles
import curve_evidence as ce


def observations(w,f):
    c=cycles(np.asarray(w,float),f);nr=len(c);mag=np.linalg.norm(c,axis=2)
    z=c-c.mean(-1,keepdims=True);harm=abs(np.fft.rfft(z,axis=-1))/48
    means=c.mean(-1);rms=np.sqrt((z*z).mean(-1));tilt=c[:,:,:,:24].mean(-1)-c[:,:,:,24:].mean(-1)
    crest=np.quantile(mag,.9,axis=-1);low=np.quantile(mag,.1,axis=-1);maxslope=abs(np.diff(mag,axis=-1)).mean(-1)
    return dict(load=np.column_stack((means.mean(1),rms.mean(1),crest.mean(1))),
                edges=np.column_stack((means.reshape(nr,-1),crest,low,maxslope)),
                pulse=np.column_stack((tilt.reshape(nr,-1),harm[:,:,:,1].reshape(nr,-1))),
                orders=np.column_stack((harm[...,2:6].mean(1).reshape(nr,-1),harm[...,6:10].mean((1,3)))))


def prepare():
    waves=np.load(CACHE/'waves.npy',mmap_mode='r');freq=np.load(ROOT/'frequency.npy');out={}
    for x,hz in zip(waves,freq):
        for k,arr in observations(x,hz).items():
            out.setdefault(k+'_mean',[]).append(arr.mean(0));out.setdefault(k+'_scatter',[]).append(np.cov(arr.T))
    np.savez_compressed(ROOT/'cycle_scatter.npz',**{k:np.stack(v).astype('float32') for k,v in out.items()})
    dump(ROOT/'cycle_scatter.json',dict(code=sha(Path(__file__)),waves=sha(CACHE/'waves.npy'),synchronization=sha(ROOT/'ready.json'),features=sha(ROOT/'cycle_scatter.npz')))
    print('Prepared repeated revolutions for',len(waves),'cuts',flush=True)


def speeds(mean,scatter,h):
    idx=np.argsort(h,kind='stable');n=len(idx);s=mean[idx].astype(float);cov=scatter[idx].astype(float)
    # Normalize units using within-cut variation; the Mahalanobis speed is independent
    # of absolute force offset and invariant to a common nonsingular linear transform before shrinkage.
    var=np.maximum(np.mean(np.diagonal(cov,axis1=1,axis2=2),axis=0),1e-10);sc=np.sqrt(var)
    s/=sc;cov/=sc[None,:,None]*sc[None,None,:]
    # Local polynomial derivative, including one-sided fits at the endpoints.
    u=(np.arange(n)+.5)/n;f=u[:,None]-u[None,:];kernel=np.exp(-.5*(f/.045)**2);mass=kernel.sum(1,keepdims=True);kernel/=mass
    offset=kernel@u;dx=u[None,:]-offset[:,None];deriv=((kernel*dx)@s)/np.maximum((kernel*dx**2).sum(1,keepdims=True),1e-8)
    pooled=(kernel@cov.reshape(n,-1)).reshape(cov.shape);diag=np.diagonal(pooled,axis1=1,axis2=2).copy()
    eye=np.eye(len(var));mat=.7*pooled+.3*diag[:,:,None]*eye[None,:,:]+.08*eye
    whiten=np.linalg.solve(mat,deriv[...,None])[...,0]
    full=np.sqrt(np.maximum((deriv*whiten).sum(1),0));diagonal=np.sqrt(np.sum(deriv**2/(diag+.08),axis=1));ordinary=np.linalg.norm(deriv,axis=1)
    return np.column_stack((full,diagonal,ordinary))


def estimates(features,ids,ht):
    out={};profiles={}
    for k in ('load','edges','pulse','orders'):
        s=speeds(features[k+'_mean'][ids],features[k+'_scatter'][ids],ht);profiles[k]=s
        for j,metric in enumerate(('joint','diagonal','euclid')):
            for power in (.5,1.,1.5):
                v=np.cumsum(s[:,j]**power);out[(k,metric,str(power))]=ce.location(ce.projection(v[:,None]).ravel())
    return out,profiles


if __name__=='__main__':
    with threadpool_limits(limits=1):prepare()
