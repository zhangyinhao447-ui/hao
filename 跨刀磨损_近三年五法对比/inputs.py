"""Signal-only views. Row numbers are for I/O and do not enter any predictor."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
from prepare import ROOT, CACHE, sha, write

SETS = {'M2': (4, 5, 6), 'PHM': (1, 4, 6)}
SEEDS = (42, 2026, 3407)
EPS = 1.e-12


def moments(x):
    mean = x.mean(-1)
    d = x - mean[..., None]
    var = (d*d).mean(-1)
    z = d / np.sqrt(np.maximum(var, EPS))[..., None]
    return [mean, var, (z**3).mean(-1), (z**4).mean(-1)]


def som_features(x):
    rms = np.sqrt((x*x).mean(-1))
    peak = abs(x).max(-1)
    fs = moments(x) + [peak / np.maximum(abs(x).mean(-1), EPS),
                        peak / np.maximum(rms, EPS), rms, np.ptp(x, axis=-1)]
    # Periodized, undecimated db1/db3 filter banks. One approximation + six details.
    db3 = np.array([.03522629188570953, -.08544127388202666, -.1350110200102546,
                    .45987750211849154, .8068915093110925, .3326705529500826])
    for low in (np.array([2**-.5, 2**-.5]), db3):
        high = low[::-1] * (-1.)**np.arange(1, len(low)+1)
        app = x
        for level in range(6):
            rolled = [np.roll(app, int(k*(2**level)), axis=-1) for k in range(len(low))]
            detail = sum(w*r for w, r in zip(high, rolled))
            app = sum(w*r for w, r in zip(low, rolled))
            fs.extend(moments(detail))
        fs.extend(moments(app))
    _, _, st = signal.stft(x, fs=25000, nperseg=256, noverlap=128, boundary=None, padded=False)
    fs.append(abs(st).argmax(-2).mean(-1) * (25000/256))
    return np.stack(fs, -1).reshape(len(x), -1).astype('f')


def sequences(x):
    # 12 consecutive, nonoverlapping windows, covering every sample.
    sequence = []
    for v in np.array_split(x, 12, axis=-1):
        n = v.shape[-1]
        p = abs(np.fft.rfft(v))**2/n**2
        f = np.fft.rfftfreq(n, 1/25000)
        total = np.maximum(p.sum(-1), EPS)
        centroid = (p*f).sum(-1)/total
        f2 = (p*f**2).sum(-1)/total
        even = v[..., :n//2*2]
        haar_detail = (even[..., 1::2]-even[..., ::2])*2**-.5
        stats = [abs(v).mean(-1), np.sqrt((v*v).mean(-1)), v.max(-1), abs(v).std(-1),
                 abs(v).max(-1), np.ptp(v, axis=-1), (p*f**3).sum(-1), centroid,
                 np.sqrt(f2), np.sqrt(np.maximum(f2-centroid**2, 0)), (haar_detail**2).mean(-1)]
        sequence.append(np.stack(stats, axis=-1).reshape(len(x), -1))
    return np.stack(sequence, axis=1).astype('f')


def prepare_views():
    for name in SETS:
        manifest = json.loads((CACHE/f'{name}_manifest.json').read_text(encoding='utf8'))
        waves = np.load(manifest['force_path'], mmap_mode='r')
        dims = {'som': (195,), 'seq': (12,33), 'fft': (3,512), 'raw': (3,512)}
        mm = {k: np.lib.format.open_memmap(CACHE/f'{name}_{k}.npy', mode='w+', dtype='float32',
                                          shape=(len(waves), *v)) for k,v in dims.items()}
        for i in range(0,len(waves),12):
            v = np.array(waves[i:i+12], dtype=float)
            sl = slice(i,i+len(v))
            mm['som'][sl] = som_features(v)
            mm['seq'][sl] = sequences(v)
            amp = abs(np.fft.rfft(v))/4096
            # Retain DC separately and cover the entire remaining half spectrum.
            mm['fft'][sl] = np.concatenate([amp[...,:1], np.stack(
                    [block.max(-1) for block in np.array_split(amp[...,1:],511,axis=-1)], -1)],axis=-1)
            mm['raw'][sl] = signal.resample_poly(v,1,8,axis=-1,padtype='line')
        for k,a in mm.items():
            a.flush()
            assert np.isfinite(a).all()
        write(CACHE/f'{name}_views.json',dict(input=manifest['waves_sha'],code=sha(__file__),
              outputs={k:sha(CACHE/f'{name}_{k}.npy') for k in dims}))
        print('Signal views complete',name,flush=True)


def load_fold(name, held, view, seed):
    src = pd.read_csv(CACHE/f'{name}_source_{held}.csv')
    ids = pd.read_csv(CACHE/f'{name}_index.csv')
    assert set(src.tool) == set(SETS[name])-{held}
    rng = np.random.default_rng(seed+427)
    src = src.iloc[rng.permutation(len(src))]
    test = rng.permutation(ids.loc[ids.tool==held,'signal_row'].to_numpy())
    assert not np.intersect1d(src.signal_row, test).size
    x = np.load(CACHE/f'{name}_{view}.npy', mmap_mode='r')
    return (x[src.signal_row],src.stage_code.to_numpy(),np.searchsorted(np.unique(src.tool),src.tool),
            x[test],test,src.signal_row.to_numpy())


if __name__=='__main__':
    prepare_views()
