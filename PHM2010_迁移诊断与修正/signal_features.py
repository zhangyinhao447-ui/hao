"""Tooth/spindle-order features on the identical archived stable slices. No target labels."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"PHM2010_四组跨刀消融"))
from prepare_phm import CACHE, DATA, dump, sha

FS = 25000
SPINDLE_HZ = 10400/60
ORDERS = np.arange(1,25)
BANDS = np.geomspace(50., FS/2, 17)
DEST = HERE/"features"


def descriptors(windows):
    # windows = sensor, segment, time. Same RMS normalization at both durations.
    n=windows.shape[-1]
    z=windows-windows.mean(-1,keepdims=True)
    window=np.hanning(n)
    power=abs(np.fft.rfft(z*window))**2/(n*np.sum(window**2))
    power[...,1:-1]*=2
    f=np.fft.rfftfreq(n,1/FS)
    rms=np.sqrt(np.mean(z*z,axis=-1))
    floor=np.maximum(rms[...,None]*1e-5,1e-10)
    width=max(1.5*FS/n,.06*SPINDLE_HZ)
    harmonics=np.stack([power[...,abs(f-k*SPINDLE_HZ)<=width].sum(-1) for k in ORDERS],axis=-1)**.5
    broad=np.stack([power[...,(f>=a)&(f<b if b<FS/2 else f<=b)].sum(-1) for a,b in zip(BANDS[:-1],BANDS[1:])],axis=-1)**.5
    log_rms=np.log(np.maximum(rms[...,None],1e-9))
    log_h=np.log(np.maximum(harmonics,floor))
    return np.concatenate((log_rms,log_h,log_h-log_rms,np.log(np.maximum(broad,floor))),axis=-1)


def packet(row):
    raw=(DATA/row.file).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row.sha256
    # Find the start by counting rows. Parse only the needed CSV bytes.
    ends=np.flatnonzero(np.frombuffer(raw,dtype=np.uint8)==10)
    lo,hi=row.start_50k-128,row.stop_exclusive_50k+128
    offset=0 if lo==0 else int(ends[lo-1])+1
    stop=int(ends[hi-1])+1 if hi<=len(ends) else len(raw)
    x=pd.read_csv(io.BytesIO(raw[offset:stop]),header=None,dtype=float).to_numpy().T
    assert x.shape==(7,8448) and np.isfinite(x).all()
    wave=resample_poly(x,1,2,axis=-1,padtype="line")[:,64:4160].astype(np.float32)
    mu=wave.mean(axis=1,dtype=np.float64)
    residual=wave.astype(np.float64)-mu[:,None]
    short=np.lib.stride_tricks.sliding_window_view(residual,1024,axis=-1)[:,::512,:]
    ds=np.concatenate((descriptors(short),descriptors(residual[:,None,:])),axis=1)
    rel=np.concatenate((short.mean(-1),np.zeros((7,1))),axis=1)
    tensor=np.concatenate((ds.swapaxes(1,2),rel[:,None,:]),axis=1)
    assert tensor.shape==(7,66,8) and np.isfinite(tensor).all()
    return wave[:3],tensor.astype(np.float32),mu


def prepare():
    DEST.mkdir(exist_ok=True)
    signature={p.name:sha(p) for p in (Path(__file__),CACHE/"inputs.json")}
    checkpoint=DEST/"ready.json"
    if checkpoint.exists():
        m=json.loads(checkpoint.read_text(encoding="utf8"))
        if m["signature"]==signature and all(sha(DEST/k)==v for k,v in m["outputs"].items()):
            return
    meta=pd.read_csv(CACHE/"cuts.csv",usecols=["file","signal_row","start_50k","stop_exclusive_50k","sha256"]).sort_values("signal_row")
    original=np.load(CACHE/"waves.npy",mmap_mode="r")
    tensors=np.empty((len(meta),7,66,8),np.float32)
    means=np.empty((len(meta),7))
    with ThreadPoolExecutor(3) as pool:
        for i,(force,tensor,mu) in enumerate(pool.map(packet,meta.itertuples(index=False))):
            np.testing.assert_array_equal(force,original[i])
            tensors[i]=tensor
            means[i]=mu
            if (i+1)%200==0: print(f"Verified {i+1} force/vibration/AE slices",flush=True)
    np.save(DEST/"orders.npy",tensors)
    np.save(DEST/"channel_means.npy",means)
    dump(checkpoint,dict(signature=signature,outputs={k:sha(DEST/k) for k in ("orders.npy","channel_means.npy")},
                         fs=FS,spindle_hz=SPINDLE_HZ,orders=ORDERS.tolist(),bands_hz=BANDS.tolist(),
                         force_check="exact 32-bit equality on all original cuts"))
    print("Feature arrays ready.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        prepare()
