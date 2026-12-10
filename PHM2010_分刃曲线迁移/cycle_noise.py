"""Measure force modulation about the spindle-synchronous mean on each existing force slice."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from tooth_features import CACHE, ROOT, cycles, sha, dump


def modulation(w,f):
    c=cycles(np.asarray(w,float),f)
    center=np.median(c,axis=0);z=c-center[None,...]
    rms=np.sqrt(np.mean(z*z,axis=0));eps=1e-7
    sigma=np.sqrt(np.mean(z*z,axis=(0,3)))
    crest=np.quantile(abs(z),.99,axis=(0,3))/np.maximum(sigma,eps)
    # Phase-binned noise level, relative coherence, envelope dynamics, and harmonics
    # of cycle-to-cycle variation; features use force units unless explicitly scaled.
    sig=np.fft.rfft(c-c.mean(-1,keepdims=True),axis=-1)/48
    ns=[1,2,3,4,6,8,10,12,16]
    orders=sig[...,ns];amp=np.abs(orders)
    coh=abs(orders.mean(0))/np.maximum(amp.mean(0),eps)
    drift=np.sqrt((abs(np.diff(orders,axis=0))**2).mean(0))
    envelope=np.sqrt((z*z).mean(-1));centered=envelope-envelope.mean(0)
    serial=(centered[:-1]*centered[1:]).mean(0)/np.maximum((centered**2).mean(0),eps)
    return np.concatenate([a.reshape(3,-1) for a in (rms.reshape(3,3,6,8).mean(-1),sigma,crest,
        amp.mean(0),amp.std(0),coh,drift,serial,np.quantile(envelope,.9,axis=0))],axis=1)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        w=np.load(CACHE/'waves.npy',mmap_mode='r');f=np.load(ROOT/'frequency.npy')
        a=np.stack([modulation(x,hz) for x,hz in zip(w,f)]);assert np.isfinite(a).all()
        np.save(ROOT/'modulation.npy',a);dump(ROOT/'modulation.json',dict(code=sha(Path(__file__)),waves=sha(CACHE/'waves.npy'),synchronization=sha(ROOT/'ready.json'),features=sha(ROOT/'modulation.npy'),shape=list(a.shape)))
        print('Modulation of recorded force',a.shape)
