"""Measure force response along continuous entry and exit ramps; length is never a classifier input."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.isotonic import isotonic_regression
from threadpoolctl import threadpool_limits

from engagement import packets
from observations import DATA,HERE,PREPARED,digest


def describe(wave):
    width=288
    starts=np.arange(0,len(wave)-width+1,72)
    x=wave[starts[:,None]+np.arange(width),:3]
    mean=x.mean(1)
    centered=x-mean[:,None,:]
    rms=np.sqrt((centered*centered).mean(1))
    q=np.quantile(centered,[.08,.92],axis=1)
    fft=np.fft.rfft(centered*np.hanning(width)[None,:,None],axis=1)/width
    hz=np.fft.rfftfreq(width,1./50000.)
    bands=[]
    for lo,hi in ((60,320),(320,760),(760,1860),(1860,3600),(3600,7200),(7200,14000),(14000,25100)):
        bands.append(np.sqrt(np.sum(abs(fft[:,(hz>=lo)&(hz<hi)])**2,axis=1)))
    hp=fft[:,3,:]
    magnitude=np.linalg.norm(hp,axis=1)
    spectral_direction=hp[:,[0,1,2]]*hp[:,[1,2,0]].conj()/np.maximum(magnitude[:,None]**2,1.e-9)
    return mean,rms,np.column_stack((mean,rms,q[1]-q[0],*bands,spectral_direction.real,spectral_direction.imag))


def ramp(edge,stable,reverse=False):
    mu,rms,extra=edge
    if reverse:
        mu,rms,extra=mu[::-1],rms[::-1],extra[::-1]
    smu,srms,sstats=[np.median(v,axis=0) for v in stable]
    # The first and last recorded revolution can still have residual contact.
    # Treat their means as low-load references whose quality is observable.
    ref=np.median(mu[:3],axis=0)
    steady=max(np.linalg.norm(smu-ref),1.e-5)
    dyn=max(np.linalg.norm(srms),1.e-5)
    dc=np.linalg.norm(mu-ref,axis=1)/steady
    ac=np.linalg.norm(rms,axis=1)/dyn
    sm=gaussian_filter1d(.72*dc+.28*ac,2.,mode='nearest')
    active=np.convolve((sm>.92).astype(float),np.ones(12),mode='valid')
    first=np.flatnonzero(active>=10)
    end=min(len(sm),int(first[0])+12) if len(first) else len(sm)
    end=max(end,14)
    level=isotonic_regression(sm[:end],increasing=True)
    chosen=[]
    for v in (.15,.35,.55,.75,.95):
        distance=np.abs(level-v)
        i=int(np.argmin(distance))
        # Adjacent blocks of this observed ramp can contribute. A distant
        # low-amplitude period later in the steady cut cannot be substituted.
        nearby=np.arange(max(i-3,0),min(i+4,end))
        weight=np.exp(-.5*((level[nearby]-v)/.10)**2)+1.e-9
        measured=np.average(extra[nearby],axis=0,weights=weight)
        measured[:3]-=ref
        chosen.append(measured)
    z=np.stack(chosen)
    low,high=z[0],z[-1]
    linear=low+np.linspace(0.,1.,5)[:,None]*(high-low)
    corrected=smu-ref
    forces=z[:,:3]
    unit=forces/np.maximum(np.linalg.norm(forces,axis=1,keepdims=True),.01)
    normal=z/np.maximum(abs(z).max(0),1.e-5)
    return dict(corrected=corrected,offset=ref,levels=z.ravel(),
                response=np.r_[(z-linear).ravel(),high-low,unit.ravel(),normal.ravel()],
                level_error=float(np.mean(np.min(abs(level[:,None]-np.array([.15,.35,.55,.75,.95])[None,:]),axis=0))),
                dynamic_fraction=float(np.median(ac[:3])))


def process(row):
    raw=(DATA/row.file).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row.sha256
    width=17280
    first,last,middle=packets(raw,[(0,width),(row.raw_samples-width,width),(row.start_50k,8192)])
    center=describe(middle)
    pair=[ramp(describe(first),center),ramp(describe(last),center,True)]
    return {k:np.stack([p[k] for p in pair]) for k in pair[0]}


def prepare():
    dst=HERE/'ordered_ramps.npz'
    ready=HERE/'ordered_ramps.json'
    inputs={p.name:digest(p) for p in (Path(__file__),HERE/'engagement.py',PREPARED/'inputs.json')}
    if ready.is_file():
        m=json.loads(ready.read_text(encoding='utf8'))
        assert m['inputs']==inputs and m['output']==digest(dst)
        return
    rows=pd.read_csv(PREPARED/'cuts.csv',usecols=['file','sha256','start_50k','raw_samples','signal_row']).sort_values('signal_row')
    np.testing.assert_array_equal(rows.signal_row,np.arange(945))
    result={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,x in enumerate(pool.map(process,rows.itertuples(index=False)),1):
            for k,z in x.items():
                result.setdefault(k,[]).append(z)
            if i%250==0 or i==945:
                print('Measured continuous ramps',i,flush=True)
    out={k:np.stack(v).astype('float32') for k,v in result.items()}
    assert all(len(v)==945 and np.isfinite(v).all() for v in out.values())
    np.savez_compressed(dst,**out)
    ready.write_text(json.dumps(dict(inputs=inputs,output=digest(dst),cuts=945,
        coverage_error_quantiles=np.quantile(out['level_error'],[.1,.5,.9]).tolist(),
        low_load_dynamic_to_central_quantiles=np.quantile(out['dynamic_fraction'],[.1,.5,.9]).tolist()),indent=2),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        prepare()
