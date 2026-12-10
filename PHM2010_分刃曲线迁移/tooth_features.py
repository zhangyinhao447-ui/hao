"""Anonymous force-only phase synchronization on each archived 4,096-point cut."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
CACHE=WORK/"PHM2010_四组跨刀消融/prepared"
FS=25000.
RPM=10400.
NPHASE=144
ROOT=HERE/"features"


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def spindle(w):
    n=w.shape[1]
    centered=w-w.mean(1,keepdims=True)
    normalized=centered/np.maximum(centered.std(1,keepdims=True),1e-5)
    # A common fundamental estimated from several multiples. Zero padding refines
    # the peak location; no across-cut sequence or cutter identity is used.
    nfft=8*n
    power=np.mean(abs(np.fft.rfft(normalized*np.hanning(n),nfft))**2,axis=0)
    guess=RPM/60.
    harmonic=np.array([1,2,3,6,9,12])
    peaks=[]; weights=[]
    for k in harmonic:
        b=k*guess*nfft/FS
        tol=b*.019+1.
        choices=np.arange(int(np.ceil(b-tol)),int(np.floor(b+tol))+1)
        peak=choices[np.argmax(power[choices])]
        a,m,c=np.log(np.maximum(power[peak-1:peak+2],1e-16))
        sub=.5*(a-c)/min(a-2*m+c,-1e-9)
        peaks.append((peak+np.clip(sub,-.5,.5))*FS/(nfft*k))
        weights.append(np.sqrt(max(power[peak],1.))*k)
    order=np.argsort(peaks)
    return float(np.asarray(peaks)[order][np.searchsorted(np.cumsum(np.array(weights)[order]),sum(weights)/2)])


def cycles(w,f):
    n=w.shape[1]
    period=FS/f
    starts=np.arange(int(n//period)-1)*period
    phase=starts[:,None]+np.arange(NPHASE)[None,:]*period/NPHASE
    t=np.arange(n)
    aligned=np.stack([np.interp(phase,t,a) for a in w],axis=1)
    # Center each tooth passage on the typical peak of the resultant load. Sorting
    # whole tooth profiles by load makes the absence of a tachometer index explicit.
    resultant=np.linalg.norm(np.median(aligned,axis=0),axis=0)
    base=np.argmax(gaussian_filter1d(resultant.reshape(3,-1).mean(0),2.,mode="wrap"))
    aligned=np.roll(aligned,NPHASE//6-base,axis=2)
    nrev=len(aligned)
    teeth=aligned.reshape(nrev,3,3,48).transpose(0,2,1,3)
    level=np.quantile(np.linalg.norm(teeth,axis=2),.9,axis=(0,2))
    return teeth[:,np.argsort(level,kind="stable")]


def properties(c):
    p=np.median(c,axis=0)
    var=np.median(abs(c-p[None,...]),axis=0)
    mag=np.linalg.norm(p,axis=1)
    change=np.gradient(p,axis=-1)
    mass=np.maximum(mag-np.quantile(mag,.10,axis=-1,keepdims=True),0.)
    total=np.maximum(mass.sum(-1),1e-8)
    angles=np.arange(48)/48.
    centroid=(mass@angles)/total
    spread=np.sqrt(np.sum(mass*(angles[None,:]-centroid[:,None])**2,axis=1)/total)
    lo,hi=np.quantile(mag,[.10,.9],axis=1)
    width=(mag>=((lo+hi)/2)[:,None]).mean(-1)
    descriptors=[p.mean(-1),np.sqrt((p*p).mean(-1)),np.quantile(p,.1,axis=-1),
                 np.quantile(p,.9,axis=-1),abs(change).mean(-1),np.sqrt((change*change).mean(-1)),
                 np.sqrt((var*var).mean(-1)),p[:,:,:24].mean(-1)-p[:,:,24:].mean(-1)]
    shape=np.column_stack([total/48,lo,hi,centroid,spread,width,
                           np.max(np.gradient(mag,axis=1),axis=1),-np.min(np.gradient(mag,axis=1),axis=1),
                           abs(np.fft.rfft(mag-mag.mean(-1,keepdims=True)))[:,1:7]/48])
    return np.column_stack((*descriptors,shape))


def extract(w):
    w=np.asarray(w,float);f=spindle(w);c=cycles(w,f)
    global_desc=properties(c)
    # 7 overlapping local windows and one whole slice, matching the original tensor.
    n=len(c);width=max(n//4,5)
    local=[c[a:a+width] for a in np.linspace(0,n-width,7).astype(int)]+[c]
    tensor=[]
    scale=np.quantile(np.linalg.norm(c,axis=2),.95)
    for s in local:
        p=np.median(s,axis=0)
        idx=np.linspace(0,47,22)
        vals=np.stack([np.stack([np.interp(idx,np.arange(48),p[t,ax]) for t in range(3)]) for ax in range(3)])
        # Remove the full-cut mean, keep both waveform level and tooth asymmetry.
        tensor.append(np.arcsinh((vals-w.mean(-1)[:,None,None])/np.maximum(scale*.08,1e-3)).reshape(3,66))
    return f,global_desc,np.stack(tensor,axis=-1)


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    signature=sha(Path(__file__))
    path=ROOT/"ready.json"
    if path.is_file():
        state=json.loads(path.read_text(encoding="utf8"))
        if state["code"]==signature and all(sha(ROOT/n)==h for n,h in state["outputs"].items()):
            return
    waves=np.load(CACHE/"waves.npy",mmap_mode="r")
    result=[extract(w) for w in waves]
    freq,desc,tensor=(np.stack(z) for z in zip(*result))
    assert tensor.shape==(945,3,66,8) and desc.shape[:2]==(945,3) and np.isfinite(desc).all()
    for k,v in (("frequency",freq),("teeth",desc),("tensor",tensor.astype("float32"))):
        np.save(ROOT/f"{k}.npy",v)
    names=["frequency.npy","teeth.npy","tensor.npy"]
    dump(path,dict(code=signature,waves=sha(CACHE/"waves.npy"),outputs={n:sha(ROOT/n) for n in names},
                   hz_quantiles=np.quantile(freq,[0,.05,.5,.95,1]).tolist(),
                   sensors="3 measured force channels; one archived 4096-point slice per cut"))
    print("Synchronized all 945 cuts.",np.quantile(freq,[0,.5,1]),desc.shape,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):prepare()
