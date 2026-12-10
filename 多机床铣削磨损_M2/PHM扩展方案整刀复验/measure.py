"""Feed measured M2 force records to the fixed PHM frequency, phase and engagement encoders."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
M2 = HERE.parent
WORK = M2.parent
PHM = WORK / 'PHM2010_切削行程与分界'
PAIRED = WORK / 'PHM2010_分刃曲线迁移'
FIRST = WORK / 'PHM2010_迁移诊断与修正'
for folder in (WORK / '多机床铣削磨损_M1', WORK / 'PHM2010_四组跨刀消融', FIRST, PAIRED, PHM):
    sys.path.insert(0, str(folder))

import prepare_m1_slices as hdf
import engagement
import phase_events
import signal_features
import tooth_features
import paired_tensor
from observations import digest


def fixed_columns(forces):
    # The published force-only readout of these two routines is independent of
    # columns 3:7. Allocate their expected input shape; no other channel is scored.
    values = np.zeros((len(forces), 7), dtype=np.float64)
    values[:, :3] = forces
    return values


def center_features(wave):
    frequency = tooth_features.spindle(wave)
    cycles = tooth_features.cycles(wave, frequency)
    width = max(len(cycles) // 4, 6)
    center = wave.mean(-1)
    paired_center = np.ascontiguousarray(wave, dtype=np.float32).mean(-1)
    scale = max(.08 * np.quantile(np.linalg.norm(cycles, axis=2), .95), .001)
    windows = [np.arange(i, i + width) for i in np.linspace(0, len(cycles) - width, 7).astype(int)]
    windows.append(np.arange(len(cycles)))
    halves = np.array([[paired_tensor.describe(cycles[j[j % 2 == parity]], paired_center, scale)
                        for j in windows] for parity in (0, 1)], dtype=np.float32).transpose(0, 2, 3, 1)
    centered = wave - center[:, None]
    short = np.lib.stride_tricks.sliding_window_view(centered, 1024, axis=-1)[:, ::512]
    spec = np.concatenate((signal_features.descriptors(short), signal_features.descriptors(centered[:, None])), axis=1)
    relative = np.column_stack((short.mean(-1), np.zeros(3)))
    orders = np.concatenate((spec.swapaxes(1, 2), relative[:, None]), axis=1).astype(np.float32)
    event = phase_events.describe(fixed_columns(wave.T), frequency)['force']
    return orders, halves, event


def edge_features(packets):
    # Input packets already have the original PHM rate, length and physical units.
    with patch.object(engagement, 'packets', lambda segments, sizes: segments):
        array, _ = engagement.summarize([fixed_columns(x) for x in packets], None)
    return [engagement.views(array[None], 'force', k)[0] for k in ('levels', 'difference')]


def check_reference():
    prep = WORK / 'PHM2010_四组跨刀消融' / 'prepared'
    table = pd.read_csv(prep / 'cuts.csv')
    waves = np.load(prep / 'waves.npy', mmap_mode='r')
    orders = np.load(FIRST / 'features/orders.npy', mmap_mode='r')
    halves = np.load(PAIRED / 'features/paired_tensor.npy', mmap_mode='r')
    with np.load(PHM / 'phase_events.npz') as event, np.load(PHM / 'engagement.npz') as edges:
        for i in (0, 316, 944):
            a, b, c = center_features(waves[i].astype(float))
            for actual, reference in [(a,orders[i,:3]),(b,halves[i]),(c,event['force'][i])]:
                np.testing.assert_array_equal(actual, reference)
            row = table.iloc[i]
            width = 576 * 48
            middle = row.start_50k + 4096
            sizes = [(0,width), (row.raw_samples-width,width), (middle-width//2,width)]
            raw = (WORK / '数据集' / row.file).read_bytes()
            packets = engagement.packets(raw, sizes)
            a, b = edge_features([v[:,:3] for v in packets])
            for actual, k in zip((a, b), ('levels', 'difference')):
                np.testing.assert_array_equal(actual, engagement.views(edges['responses'][i:i+1], 'force', k)[0])
    print('PHM reference: central and edge force encoders matched on all three cutters', flush=True)


def extract(tool):
    target = HERE / 'measurements'
    target.mkdir(exist_ok=True)
    folder = M2 / 'one_slice_per_run'
    table = pd.read_csv(folder / 'per_tool_wear_stage_labels.csv',
                        usecols=['signal_row','tool','file','sha256','start_sample','stop_sample_exclusive'])
    rows = table[table.tool == tool].sort_values('signal_row')
    means = np.load(folder / 'force_means.npy')
    values = {k: [] for k in ('orders', 'halves', 'event', 'entry', 'response', 'wave_hash')}
    half_rate_width = 576 * 48 // 2
    for pos, row in enumerate(rows.itertuples(index=False), 1):
        raw = (hdf.DATA / row.file).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row.sha256
        force = np.column_stack([hdf.published_vector(raw, k) for k in hdf.FIELD_NAMES[1:4]])
        wave = force[row.start_sample:row.stop_sample_exclusive].T.astype(np.float32)
        assert wave.shape == (3,4096)
        general = wave.astype(np.float64)
        np.testing.assert_allclose(general.mean(1), means[row.signal_row], rtol=1e-6, atol=1e-6)
        a, b, c = center_features(general)
        center = row.start_sample + 2048
        starts = [0, len(force) - half_rate_width, center - half_rate_width // 2]
        assert starts[2] >= half_rate_width and starts[2] + half_rate_width <= starts[1]
        segments = [resample_poly(force[s:s+half_rate_width], 2, 1, axis=0, padtype='line') for s in starts]
        d, e = edge_features(segments)
        for key, value in zip(values, (a, b, c, d, e, hashlib.sha256(wave.tobytes()).hexdigest())):
            values[key].append(value)
        if pos % 200 == 0:
            print('Measured', tool, pos, flush=True)
    output = target / f'T{tool}.npz'
    stacked = {k:np.stack(v) for k,v in values.items()}
    assert all(np.isfinite(stacked[k]).all() for k in values if k != 'wave_hash')
    np.savez(output, row=rows.signal_row.to_numpy(), **stacked)
    output.with_suffix('.json').write_text(json.dumps(dict(sha256=digest(output), script=digest(Path(__file__)),
        input_hashes_checked=len(rows), source_rate=25000, edge_rate=50000, encoder_rpm=10400, encoder_sectors=3)), encoding='utf8')
    print('Saved real force measurements', tool, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('reference','4','5','6'))
    task = parser.parse_args().task
    with threadpool_limits(limits=1):
        check_reference() if task == 'reference' else extract(int(task))
