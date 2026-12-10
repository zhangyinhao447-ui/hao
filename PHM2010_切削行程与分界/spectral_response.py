"""Observe relative phase, cross-axis coherence, and vibration per unit force in one cut."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from observations import DATA,HERE,PREPARED,digest


def spectral_matrix(spectrum,band):
    sample=spectrum[:,band,:].reshape(-1,spectrum.shape[-1]);density=sample.T@sample.conj()/len(sample)
    power=np.maximum(np.diag(density).real,1e-14);amp=np.sqrt(power);coherence=density/(amp[:,None]*amp[None,:]);return amp,coherence


def descriptors(half,fs,spindle):
    size=int(round(fs*.02048));hop=size//4
    windows=np.lib.stride_tricks.sliding_window_view(half,size,axis=1)[:,::hop,:]
    centered=windows-windows.mean(-1,keepdims=True);fft=np.fft.rfft(centered*np.hanning(size),axis=-1).transpose(1,2,0)/size
    freq=np.fft.rfftfreq(size,1/fs);resolution=fs/size
    bands=[abs(freq-k*spindle)<=1.35*resolution for k in (1,2,3,6,9,12,18,24)]
    edges=[80,350,750,1500,3000,6500,10000,12500]+([17500,25001] if fs>25000 else [])
    bands += [(freq>=lo)&(freq<hi) for lo,hi in zip(edges,edges[1:])]
    force=[];coupled=[]
    for band in bands:
        amp,c=spectral_matrix(fft,band);pairs=c[np.triu_indices(3,1)];a=amp[:3]
        # Log-gains cancel a common force scale. Real and imaginary coherence
        # preserve a relative oscillation phase that amplitude spectra discard.
        force.extend(np.r_[np.log(a/a.mean()),pairs.real,pairs.imag,abs(pairs)**2])
        # Regularise the input spectral matrix, because the three forces from a
        # single tooth engagement can be nearly collinear in a narrow band.
        out=c[3:,:3];transfer=np.linalg.solve(c[:3,:3].T+np.eye(3)*.12,out.T).T
        multiple=np.sum(transfer*out.conj(),axis=1).real
        gain=np.log(np.maximum(abs(transfer)*amp[3:,None]/a,1e-7));coupled.extend(np.r_[gain.ravel(),transfer.real.ravel(),transfer.imag.ravel(),multiple])
    # Phase consistency between harmonic pairs and their sum within each real
    # half-window is independent of an arbitrary initial spindle angle.
    for q,r in ((1,2),(1,3),(2,4),(3,3),(3,6),(6,6),(6,9)):
        first,second,third=[fft[:,np.argmin(abs(freq-k*spindle))] for k in (q,r,q+r)]
        product=first*second;norm=np.sqrt(np.sum(abs(product)**2,axis=0)*np.sum(abs(third)**2,axis=0))
        bispectrum=np.sum(product*third.conj(),axis=0)/np.maximum(norm,1e-14)
        force.extend(np.r_[bispectrum[:3].real,bispectrum[:3].imag]);coupled.extend(np.r_[bispectrum[3:].real,bispectrum[3:].imag])
    return np.asarray(force,np.float32),np.asarray(coupled,np.float32)


def process(req):
    row,reference,spindle=req;data=(DATA/row.file).read_bytes();assert hashlib.sha256(data).hexdigest()==row.sha256
    endings=np.flatnonzero(np.frombuffer(data,dtype=np.uint8)==10);lo=row.start_50k-128;hi=row.start_50k+8192+128
    raw=pd.read_csv(io.BytesIO(data[int(endings[lo-1])+1:int(endings[hi-1])+1]),header=None,dtype=float).to_numpy().T
    assert raw.shape==(7,8448);low=resample_poly(raw,1,2,axis=1,padtype='line')[:,64:4160].astype(np.float32);np.testing.assert_array_equal(low[:3],reference)
    result={}
    for name,fs,wave in [('original',25000,low),('native',50000,raw[:,128:-128])]:
        features=[descriptors(half.astype(float),fs,spindle) for half in np.split(wave,2,axis=1)]
        result[name+'_force']=np.stack([f for f,_ in features]);result[name+'_coupled']=np.stack([v for _,v in features])
    return result


def prepare():
    data=HERE/'cross_spectra.npz';ready=HERE/'cross_spectra.json';freqfile=HERE.parent/'PHM2010_分刃曲线迁移/features/frequency.npy'
    source={str(k.relative_to(HERE.parent)):digest(k) for k in (Path(__file__),PREPARED/'inputs.json',PREPARED/'waves.npy',freqfile)}
    if ready.exists():
        info=json.loads(ready.read_text(encoding='utf8'));assert info['source']==source and info['output']==digest(data);return
    table=pd.read_csv(PREPARED/'cuts.csv',usecols=['file','signal_row','start_50k','sha256']).sort_values('signal_row');np.testing.assert_array_equal(table.signal_row,np.arange(945))
    central=np.load(PREPARED/'waves.npy',mmap_mode='r');spindle=np.load(freqfile);collection={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,rec in enumerate(pool.map(process,zip(table.itertuples(index=False),central,spindle)),1):
            for k,v in rec.items():collection.setdefault(k,[]).append(v)
            if i%250==0 or i==945:print('Verified spectral measurements',i,flush=True)
    outputs={k:np.stack(v) for k,v in collection.items()};assert all(np.isfinite(v).all() and v.shape[:2]==(945,2) for v in outputs.values())
    np.savez_compressed(data,**outputs);ready.write_text(json.dumps(dict(source=source,output=digest(data),shapes={k:list(v.shape) for k,v in outputs.items()},force_25k_equal_to_main=True),indent=2),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):prepare()
