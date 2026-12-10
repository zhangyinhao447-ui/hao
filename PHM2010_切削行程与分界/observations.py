"""Extract matched, repeated observations along genuine PHM cutting passes."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / '数据集'
PREPARED = HERE.parent / 'PHM2010_四组跨刀消融' / 'prepared'
POSITIONS = np.array([.12, .25, .37, .50, .63, .75, .88])
FREQUENCY = 25000.


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def summarize(wave):
    # Two disjoint real time intervals inside each 4,096-point window.
    x = wave.reshape(7, 2, 2048).transpose(1, 0, 2).astype(float)
    force_min = np.linalg.norm(x[:, :3], axis=1, keepdims=True)
    vib_min = np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
    x = np.concatenate((x, force_min, vib_min), axis=1)
    mean = x.mean(-1)
    dev = x - mean[:, :, None]
    rms = np.sqrt(np.mean(dev**2, axis=-1))
    unit = dev / np.maximum(rms[:, :, None], 1e-10)
    quantiles = np.quantile(dev, [.05, .25, .75, .95], axis=-1)
    rows = [mean, rms, *quantiles, np.mean(unit**3, axis=-1), np.mean(unit**4, axis=-1)]
    taper = np.hanning(x.shape[-1])
    power = abs(np.fft.rfft(dev*taper))**2 / (x.shape[-1]*sum(taper**2))
    power[:, :, 1:-1] *= 2
    hz = np.fft.rfftfreq(x.shape[-1], 1/FREQUENCY)
    spindle = 10400./60.
    for k in (1, 2, 3, 6, 9, 12, 15, 18, 21, 24):
        width = max(1.6*FREQUENCY/x.shape[-1], .05*spindle)
        relevant = np.abs(hz-k*spindle) <= width
        rows.append(np.log(np.maximum(np.sqrt(power[:, :, relevant].sum(-1)), 1e-7)))
    edges = (0, 150, 350, 700, 1400, 2800, 5000, 8000, 12501)
    for lo, hi in zip(edges, edges[1:]):
        amp = np.sqrt(power[:, :, (hz>=lo)&(hz<hi)].sum(-1))
        rows.extend((np.log(np.maximum(amp,1e-7)), amp/np.maximum(rms,1e-7)))
    return np.stack(rows, axis=-1).astype('float32')


def packet(item):
    row, central = item
    data = (DATA/row.file).read_bytes()
    assert hashlib.sha256(data).hexdigest() == row.sha256
    newline = np.flatnonzero(np.frombuffer(data,dtype=np.uint8)==10)
    span = row.segment_hi_50k-row.segment_lo_50k
    starts = row.segment_lo_50k + (POSITIONS*span).astype(int) - 4096
    starts[3] = row.start_50k
    assert starts[0]-128 >= row.segment_lo_50k and starts[-1]+8320 <= row.segment_hi_50k
    assert (np.diff(starts)>8192).all()
    ans = []
    for j, start in enumerate(starts):
        lo, hi = start-128, start+8192+128
        initial = int(newline[lo-1]+1) if lo else 0
        stop = int(newline[hi-1]+1) if hi<=len(newline) else len(data)
        raw = pd.read_csv(io.BytesIO(data[initial:stop]),header=None,dtype=float).to_numpy().T
        assert raw.shape==(7,8448)
        wave = resample_poly(raw,1,2,axis=1,padtype='line')[:,64:4160].astype('float32')
        if j==3:np.testing.assert_array_equal(central,wave[:3])
        ans.append(summarize(wave))
    return np.stack(ans)


def prepare():
    features=HERE/'observations.npy';ready=HERE/'observations.json'
    inputs={f.name:digest(f) for f in (Path(__file__),PREPARED/'inputs.json',PREPARED/'waves.npy')}
    if ready.exists():
        meta=json.loads(ready.read_text(encoding='utf8'))
        if meta['inputs']==inputs and meta['output']==digest(features):return
    tab=pd.read_csv(PREPARED/'cuts.csv',usecols=['file','signal_row','segment_lo_50k','segment_hi_50k','start_50k','sha256']).sort_values('signal_row')
    center=np.load(PREPARED/'waves.npy',mmap_mode='r');np.testing.assert_array_equal(tab.signal_row,np.arange(945));outputs=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, rec in enumerate(pool.map(packet,zip(tab.itertuples(index=False),center)),1):
            outputs.append(rec)
            if i%150==0 or i==len(tab):print('Verified physical cutting passes',i,flush=True)
    a=np.stack(outputs);assert a.shape[:4]==(945,7,2,9) and np.isfinite(a).all()
    np.save(features,a);ready.write_text(json.dumps(dict(inputs=inputs,output=digest(features),positions=POSITIONS.tolist(),shape=list(a.shape),
        reference_center_identical=True,physical_cuts=945,channels=['Fx','Fy','Fz','ax','ay','az','AE','|F|','|a|']),indent=2),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):prepare()
