"""Observe partial-load and full-load responses on the same genuine cutting pass."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from observations import DATA, HERE, PREPARED, digest


def packets(raw, positions):
    nl = np.flatnonzero(np.frombuffer(raw, dtype=np.uint8) == 10)
    def take(start, length):
        end = start+length
        begin = int(nl[start-1])+1 if start else 0
        stop = int(nl[end-1])+1 if end <= len(nl) else len(raw)
        z = pd.read_csv(io.BytesIO(raw[begin:stop]), header=None, dtype=np.float64).to_numpy()
        assert z.shape == (length, 7) and np.isfinite(z).all()
        return z
    return [take(start, length) for start, length in positions]


def block_features(x):
    # Approximately two spindle revolutions per block at the recorded 50 kHz.
    # Exposure is measured from dynamic force amplitude, independently in each
    # real record. Neither its length nor the onset time becomes a feature.
    window = 576
    x = x[:len(x)//window*window].reshape(-1, window, 7)
    center = x.mean(1)
    fluct = x-center[:,None,:]
    signal = np.median(np.linalg.norm(fluct[:,:,:3], axis=2), axis=1)
    rms = np.sqrt((fluct**2).mean(1))
    upper, lower = np.quantile(fluct, [.90, .10], axis=1)
    spectrum = np.abs(np.fft.rfft(fluct*np.hanning(window)[None,:,None], axis=1))**2/window**2
    hz = np.fft.rfftfreq(window, 1./50000.)
    descriptor = [center, rms, upper-lower,
                  (fluct**3).mean(1)/np.maximum(rms**3, 1.e-12)]
    for lo, hi in ((80.,410.),(410.,650.),(800.,1800.),(1800.,4000.),(4000.,8000.),(8000.,16500.),(16500.,25100.)):
        amplitude = np.sqrt(spectrum[:, (hz >= lo)&(hz < hi)].sum(1))
        descriptor.append(np.log(np.maximum(amplitude, 1.e-7)))
    return signal, np.stack(descriptor, axis=2)


def summarize(raw, sizes):
    first, last, center = [block_features(v) for v in packets(raw, sizes)]
    force_scale = max(float(np.median(center[0])), 1.e-4)
    out = []
    quality = []
    for direction, edge in enumerate((first, last)):
        exposure = edge[0]/force_scale
        views = []
        for half in (0, 1):
            e = exposure[half::2]
            x = edge[1][half::2]
            stable = np.median(center[1][half::2], axis=0)
            # Independent alternating 2-revolution blocks. Same partial-load
            # levels are compared between knives; record trigger timing is discarded.
            anchor = []
            residual = []
            for level in (.2, .45, .75, 1.):
                use = np.argsort(abs(e-level), kind='stable')[:4]
                measured = np.median(x[use], axis=0)
                anchor.append(measured)
                residual.append(measured-stable)
            low, partial, higher, high = anchor
            # When engagement changes, a constant offset cancels in this response.
            # Departures from linear interpolation reflect changes in waveform shape.
            fall = np.stack((partial-(.6875*low+.3125*high),
                             higher-(.3125*low+.6875*high), high-low, *residual))
            views.append(np.concatenate((np.stack(anchor), fall), axis=0))
            quality.append([direction, float(np.min(e)), float(np.max(e))])
        out.append(np.stack(views))
    return np.stack(out).astype('float32'), quality


def packet(record):
    raw = (DATA/record.file).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == record.sha256
    width = 576*48
    center = record.start_50k+4096
    assert width < center-width//2 and center+width//2 < record.raw_samples-width
    return summarize(raw, [(0, width), (record.raw_samples-width, width), (center-width//2, width)])


def prepare():
    destination = HERE/'engagement.npz'
    receipt = HERE/'engagement.json'
    inputs = {p.name:digest(p) for p in (Path(__file__), PREPARED/'inputs.json')}
    if receipt.is_file():
        prev = json.loads(receipt.read_text(encoding='utf8'))
        assert prev['inputs'] == inputs and digest(destination) == prev['output']
        return
    rows = pd.read_csv(PREPARED/'cuts.csv', usecols=['signal_row','raw_samples','start_50k','file','sha256']).sort_values('signal_row')
    np.testing.assert_array_equal(rows.signal_row, np.arange(945))
    results, quality = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (z, q) in enumerate(pool.map(packet, rows.itertuples(index=False)), 1):
            results.append(z)
            quality.append(q)
            if i%200 == 0 or i == len(rows):
                print('Measured partial engagement', i, flush=True)
    z = np.stack(results)
    assert z.shape == (945,2,2,11,7,11) and np.isfinite(z).all()
    np.savez_compressed(destination, responses=z)
    q = np.array(quality)[:,:,1:]
    receipt.write_text(json.dumps(dict(inputs=inputs, output=digest(destination), shape=z.shape,
        description='seven measured channels; each cut observed at four relative dynamic load levels',
        exposure_quantiles=np.quantile(q,[.1,.5,.9],axis=(0,1)).tolist()), indent=2), encoding='utf8')


def views(z, modality, response):
    channels = (0,1,2) if modality == 'force' else (3,4,5,6)
    selected = np.take(z, channels, axis=4)
    a = selected[:,:,:,:4] if response == 'levels' else selected[:,:,:,4:]
    both = np.concatenate((.5*(a[:,0]+a[:,1]), a[:,1]-a[:,0]), axis=2)
    return both.reshape(len(z), 2, -1)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        prepare()
