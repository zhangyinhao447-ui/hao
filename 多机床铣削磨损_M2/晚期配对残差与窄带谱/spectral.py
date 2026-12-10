"""Fit a donor-only line dictionary and describe the remaining broadband signal in physical units."""
import argparse
import hashlib

import numpy as np
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

from experiment import OUT, HERE, rec, metadata, save_arrays, digest

N = rec.N
K = 8
SEARCH_RADIUS = 3
EDGES = np.array([1,16,32,64,128,256,512,1024,1536,N//2+1])
BANDS = len(EDGES)-1
SIDE_DIM = K + 3*K + 3*BANDS
T = np.arange(N)/N
HANN = np.hanning(N)


def read_wave(row):
    raw = (rec.prep.DATA/row.file).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row.sha256
    cut = slice(int(row.start_sample),int(row.stop_sample_exclusive))
    wave = np.stack([rec.prep.published_vector(raw,"force_sensor_"+a)[cut] for a in "xyz"])
    assert wave.shape == (3,N) and np.isfinite(wave).all()
    return wave


def line_strength(wave):
    amp = abs(np.fft.rfft((wave-wave.mean(axis=-1,keepdims=True))*HANN))
    return np.sqrt(np.mean((amp/np.maximum(np.linalg.norm(amp,axis=-1,keepdims=True),1e-12))**2,axis=-2))


def centers_from_real(waves):
    profile = np.median(line_strength(waves),axis=0)
    peaks, _ = find_peaks(profile,distance=10)
    usable = peaks[(peaks>=5)&(peaks*rec.FS/N<=rec.FREQ_MAX)]
    if len(usable)<K:
        raise ValueError("Insufficient separated source peaks for this protocol")
    return np.sort(usable[np.argsort(profile[usable],kind="stable")[-K:]])


def describe(wave, centers):
    signal = wave-wave.mean(axis=1,keepdims=True)
    strength = line_strength(signal)
    windows = centers[:,None]+np.arange(-SEARCH_RADIUS,SEARCH_RADIUS+1)
    bins = windows[np.arange(K),np.argmax(strength[windows],axis=1)]
    left,mid,right = np.log(np.maximum(strength[bins[:,None]+[-1,0,1]],1e-15)).T
    delta = np.clip(.5*(left-right)/np.minimum(left-2*mid+right,-1e-12),-.5,.5)
    freq = bins+delta
    angle = 2*np.pi*T[:,None]*freq
    design = np.column_stack((np.cos(angle),np.sin(angle)))
    coef = np.linalg.lstsq(design,signal.T,rcond=None)[0]
    complex_amp = (coef[:K]-1j*coef[K:]).T
    residual = signal-(design@coef).T
    power = abs(np.fft.rfft(residual)/N)**2
    power[:,1:-1] *= 2
    band_rms = np.column_stack([np.sqrt(power[:,a:b].sum(axis=1)) for a,b in zip(EDGES[:-1],EDGES[1:])])
    side = np.r_[freq-centers,np.log(np.maximum(abs(complex_amp),1e-7)).ravel(),
                 np.log(np.maximum(band_rms,1e-7)).ravel()]
    assert len(side)==SIDE_DIM and np.isfinite(side).all()
    return side,complex_amp


def render(side, centers, relative_phase, seed):
    """Absolute phase is sampled; only source-aggregated inter-channel phase is available."""
    rng=np.random.default_rng(seed)
    bins=centers+np.clip(side[:K],-SEARCH_RADIUS-.5,SEARCH_RADIUS+.5)
    amplitude=np.exp(side[K:4*K]).reshape(3,K)
    band_rms=np.exp(side[4*K:]).reshape(3,BANDS)
    phi=rng.uniform(-np.pi,np.pi,K)
    lines=(amplitude[...,None]*np.cos(2*np.pi*bins[None,:,None]*T+relative_phase[...,None]+phi[None,:,None])).sum(axis=1)
    freq=np.fft.rfft(rng.standard_normal((3,N)),axis=1)
    freq[:,0]=0
    for j,(a,b) in enumerate(zip(EDGES[:-1],EDGES[1:])):
        power=abs(freq[:,a:b])**2*2
        if b==N//2+1:
            power[:,-1] *= .5
        freq[:,a:b] *= (band_rms[:,j]*N/np.sqrt(power.sum(axis=1)))[:,None]
    return lines+np.fft.irfft(freq,n=N),bins


def fit(tool):
    meta,_=metadata()
    rows=meta[(meta.tool==tool)&(meta.stage_code==2)].sort_values("run")
    waves=np.stack([read_wave(row) for row in rows.itertuples()])
    centers=centers_from_real(waves)
    pairs=[describe(wave,centers) for wave in waves]
    side=np.stack([s for s,_ in pairs])
    lines=np.stack([c for _,c in pairs])
    ref_axis=(abs(lines)**2).mean(axis=0).argmax(axis=0)
    ref=lines[:,ref_axis,np.arange(K)]
    phase=np.angle((lines*np.conj(ref[:,None,:])).sum(axis=0))
    path=OUT/f"source_spectrum_T{tool}.npz"
    save_arrays(path,dict(rows=rows.signal_row.to_numpy(),centers=centers,phase=phase,side=side),dict(
        donor=tool,files=len(rows),rules=digest(HERE/"spectral.py"),manifest=digest(rec.M2/"one_slice_per_run"/"per_tool_wear_stage_labels.csv")))
    print(f"T{tool}: {len(rows)} source files, frequencies Hz {np.round(centers*rec.FS/N,1)}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tool",type=int,choices=(4,5,6))
    with threadpool_limits(limits=1):
        fit(p.parse_args().tool)
