"""Measure non-synchronous events by the loading phase of each observed tooth passage."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt
from threadpoolctl import threadpool_limits

from engagement import packets
from observations import DATA, HERE, PREPARED, digest


ARCHIVE = HERE.parent / 'PHM2010_分刃曲线迁移' / 'features'
FS = 25000.


def describe(raw, spindle):
    n = len(raw)
    signals = [raw[:, :3]]
    # Vibrational energy is independent of the already-demodulated seventh channel.
    for lo, hi in ((1500., 4200.), (4200., 8100.), (8100., 11900.)):
        sos = butter(3, (lo, hi), btype='bandpass', fs=FS, output='sos')
        band = sosfiltfilt(sos, raw[:, 3:6], axis=0)
        signals.append(np.sqrt(np.maximum(gaussian_filter1d(band**2, 2., axis=0), 0.)))
    signals.append(raw[:, 6:])
    values = np.column_stack(signals)
    pitch = FS / spindle
    phase = pitch * (np.arange(int(n // pitch) - 1)[:, None] + np.arange(144) / 144.)
    all_rev = np.stack([np.interp(phase, np.arange(n), s) for s in values.T], axis=-1)
    load = np.linalg.norm(np.median(all_rev[:, :, :3], axis=0), axis=-1)
    offset = int(np.argmax(gaussian_filter1d(load.reshape(3, 48).mean(0), 2., mode='wrap')))
    rev = np.roll(all_rev, 24-offset, axis=1).reshape(-1, 3, 48, values.shape[1])
    result = {'force': [], 'acoustic': []}
    for parity in (0, 1):
        observed = rev[parity::2]
        template = np.median(rev[1-parity::2], axis=0)
        typical = gaussian_filter1d(np.linalg.norm(template[:, :, :3], axis=-1), 1.8, axis=1, mode='wrap')
        gradient = np.gradient(typical, axis=1)
        rank = np.argsort(np.argsort(typical, axis=1), axis=1)
        # Equal-sized masks use force only. All measured vibration and AE samples
        # are thus compared in the same physically observed portions of a passage.
        mask = [rank < 12, rank >= 36]
        middle = (rank >= 12) & (rank < 36)
        for sign in (1., -1.):
            best = np.argsort(np.where(middle, sign * gradient, -np.inf), axis=1)[:, -12:]
            m = np.zeros_like(middle)
            np.put_along_axis(m, best, True, axis=1)
            mask.append(m)
        force = np.abs(observed[:, :, :, :3] - template[None, :, :, :3])
        force = np.concatenate((force, np.linalg.norm(force, axis=-1, keepdims=True)), axis=-1)
        for modality, z in [('force', force), ('acoustic', observed[:, :, :, 3:])]:
            # The acoustic column is the one released by PHM, with its original
            # instrument scale; there is no claim about unrecorded AE carrier waves.
            z = np.abs(z)
            per_tooth = []
            for j in range(3):
                half = z[:, j]
                low = half[:, mask[0][j]].reshape(-1, z.shape[-1])
                center = np.median(low, axis=0)
                mad = np.median(abs(low-center), axis=0)
                floor = 1.e-5 * np.maximum(np.quantile(abs(half), .85, axis=(0, 1)), 1.e-4)
                scale = np.maximum(mad, floor)
                values_by_phase = []
                for m in mask:
                    obs = half[:, m[j]].reshape(-1, z.shape[-1])
                    q50, q90 = np.quantile(obs, [.50, .90], axis=0)
                    fraction = np.mean(obs > center + 3 * scale, axis=0)
                    values_by_phase.append(np.r_[np.log(q50 + floor), np.log(q90 + floor),
                                                 fraction, np.arcsinh((q90 - center) / scale)])
                levels = np.stack(values_by_phase)
                per_tooth.append(np.r_[levels.ravel(), levels[2] - levels[3], levels[1] - levels[0]])
            features = np.stack(per_tooth)
            result[modality].append(np.r_[features.mean(0), np.ptp(features, axis=0)])
    return {k: np.stack(v).astype(np.float32) for k, v in result.items()}


def process(args):
    row, frequency, reference = args
    content = (DATA / row.file).read_bytes()
    assert hashlib.sha256(content).hexdigest() == row.sha256
    central = packets(content, [(row.start_50k - 128, 8448)])[0].T
    wave = resample_poly(central, 1, 2, axis=1, padtype='line')[:, 64:4160].astype(np.float32)
    np.testing.assert_array_equal(wave[:3], reference)
    return describe(wave.T.astype(float), frequency)


def prepare():
    path = HERE / 'phase_events.npz'
    log = HERE / 'phase_events.json'
    files = [Path(__file__), HERE / 'engagement.py', PREPARED / 'inputs.json', PREPARED / 'waves.npy', ARCHIVE / 'frequency.npy']
    sources = {str(p.relative_to(HERE.parent)): digest(p) for p in files}
    if log.exists():
        meta = json.loads(log.read_text(encoding='utf8'))
        assert meta['source'] == sources and meta['output'] == digest(path)
        return
    table = pd.read_csv(PREPARED / 'cuts.csv', usecols=['signal_row', 'file', 'start_50k', 'sha256']).sort_values('signal_row')
    np.testing.assert_array_equal(table.signal_row, np.arange(945))
    waves = np.load(PREPARED / 'waves.npy', mmap_mode='r')
    freq = np.load(ARCHIVE / 'frequency.npy')
    groups = {'force': [], 'acoustic': []}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, record in enumerate(pool.map(process, zip(table.itertuples(index=False), freq, waves)), 1):
            for k, z in record.items():
                groups[k].append(z)
            if i % 300 == 0 or i == 945:
                print('Measured phase-conditioned events', i, flush=True)
    data = {k: np.stack(v) for k, v in groups.items()}
    assert all(v.shape[:2] == (945,2) and np.isfinite(v).all() for v in data.values())
    np.savez_compressed(path, **data)
    log.write_text(json.dumps(dict(source=sources, output=digest(path), shapes={k:v.shape for k,v in data.items()},
                                   original_central_forces_match=True), indent=2), encoding='utf8')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        prepare()
