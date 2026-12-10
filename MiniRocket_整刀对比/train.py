"""Source-only, cross-cutter selection for the authors' multivariate MiniRocket."""
import argparse
import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(HERE / 'upstream'), str(WORK / 'tmp' / 'miniRocketDeps'),
                str(WORK / '公开源码_三项留刀对比')]

import numpy as np
import pandas as pd
import numba
import minirocket_multivariate as rocket
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from common import CACHE, SETS, SEEDS, digest, dump, read, save, valid, waves

ALPHAS = np.logspace(-3, 3, 10)
METHOD = 'MiniRocket'
NORM = 'source_l2'
SOURCE_SHA = 'e48c16b9b9b122d3794638d4e01303396c2db76f44b561b6cd6b21331035d940'


@numba.njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


def byte_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def training_scores(wave, groups, train, target, labels, seed, slots, filename, wave_sha):
    """Fit on train alone. The other cutters only enter as independent queries."""
    y = labels.loc[train].to_numpy(dtype=int)
    identity = dict(seed=int(seed), train_ids=byte_hash(train), target_ids=byte_hash(target),
                    labels_sha=byte_hash(y), input_sha=wave_sha, upstream_sha=SOURCE_SHA,
                    source=list(map(int, np.unique(groups[train]))), grid=list(map(int, slots)))
    if valid(filename):
        assert read(filename.with_suffix('.json'))['identity'] == identity
        return
    assert not np.intersect1d(train, target).size
    assert not set(groups[train]) & set(groups[target])
    np.testing.assert_array_equal(np.unique(y), [0, 1, 2])
    t0 = time.perf_counter()
    np.random.seed(seed)
    seed_numba(seed)
    x_train = wave[train]
    params = rocket.fit(x_train, num_features=10000, max_dilations_per_kernel=32)
    z = rocket.transform(x_train, params).astype('float64')
    del x_train
    assert z.shape == (len(train), 9996) and np.isfinite(z).all()
    # Reproduce sklearn's historical normalize=True: center each column and divide by its source L2 norm.
    center = z.mean(0)
    z -= center
    scale = np.linalg.norm(z, axis=0)
    scale[scale < 1.e-12] = 1.
    z /= scale
    y_binary = np.where(y[:, None] == np.arange(3), 1., -1.)
    intercept = y_binary.mean(0)
    gram = z @ z.T
    dual = {}
    for slot in slots:
        regularized = gram.copy()
        regularized.flat[::len(train) + 1] += ALPHAS[slot]
        dual[slot] = cho_solve(cho_factor(regularized, check_finite=False), y_binary - intercept,
                               check_finite=False)
    del gram, regularized
    q = rocket.transform(wave[target], params).astype('float64')
    q -= center
    q /= scale
    kernel = q @ z.T
    outputs = {f'score_{slot}': kernel @ dual[slot] + intercept for slot in slots}
    # An independent sklearn primal/dual implementation verifies the decision function for every fit.
    check_slot = slots[len(slots) // 2]
    reference = RidgeClassifier(alpha=float(ALPHAS[check_slot]), solver='cholesky').fit(z, y)
    check = np.linspace(0, len(q) - 1, min(37, len(q)), dtype=int)
    np.testing.assert_allclose(outputs[f'score_{check_slot}'][check], reference.decision_function(q[check]),
                               rtol=2e-8, atol=2e-8)
    assert all(np.isfinite(v).all() and v.shape == (len(q), 3) for v in outputs.values())
    model_path = filename.with_name(filename.stem + '_model.npz')
    coefficients = np.stack([z.T @ dual[slot] for slot in slots])
    np.testing.assert_allclose(q[check] @ coefficients[0] + intercept, outputs[f'score_{slots[0]}'][check],
                               rtol=2e-8, atol=2e-8)
    save(model_path, dict(num_channels=params[0], channel_indices=params[1], dilations=params[2],
                          features_per_dilation=params[3], biases=params[4], source_center=center,
                          source_l2=scale, alpha_slots=slots, coefficients=coefficients, intercept=intercept),
         identity=identity)
    elapsed = round(time.perf_counter() - t0, 1)
    save(filename, dict(ids=target, **outputs), identity=identity, model_sha=digest(model_path), seconds=elapsed)
    print('Fitted', filename.relative_to(HERE), f'({elapsed} s)', flush=True)


def run(dataset, seeds):
    assert digest(Path(rocket.__file__)) == SOURCE_SHA
    wave = waves(dataset)
    assert wave.dtype == np.float32 and wave.shape[1:] == (3, 4096)
    wave_sha = read(CACHE / f'{dataset}_manifest.json')['waves_sha']
    index = pd.read_csv(CACHE / f'{dataset}_index.csv', usecols=['signal_row', 'tool']).sort_values('signal_row')
    np.testing.assert_array_equal(index.signal_row, np.arange(len(wave)))
    groups = index.tool.to_numpy()
    for seed in seeds:
        for held in SETS[dataset]:
            sources = sorted(set(SETS[dataset]) - {held})
            visible = pd.read_csv(CACHE / f'{dataset}_source_{held}.csv').set_index('signal_row')
            train = np.flatnonzero(groups != held)
            target = np.flatnonzero(groups == held)
            np.testing.assert_array_equal(visible.index, train)
            np.testing.assert_array_equal(visible.tool, groups[train])
            folder = HERE / 'unified' / METHOD / dataset / f'held_{held}' / str(seed)
            direction_scores = []
            validations = []
            for donor in sources:
                tr = np.flatnonzero(groups == donor)
                # Reuse each source-only fit for both potential recipients; targets never enter fitting.
                rest = np.flatnonzero(groups != donor)
                selection = np.flatnonzero(groups[rest] == next(tool for tool in sources if tool != donor))
                cache = HERE / 'single_source' / dataset / str(donor) / f'{seed}.npz'
                training_scores(wave, groups, tr, rest, visible.stage_code, seed, tuple(range(10)), cache, wave_sha)
                with np.load(cache) as saved:
                    np.testing.assert_array_equal(saved['ids'], rest)
                    part = {k: saved[k][selection] for k in saved.files}
                path = folder / f'from_{donor}_{NORM}.npz'
                if not valid(path):
                    save(path, part, single_source_sha=digest(cache), source=[donor])
                else:
                    assert read(path.with_suffix('.json'))['single_source_sha'] == digest(cache)
                true = visible.loc[part['ids'], 'stage_code']
                direction_scores.append([float(f1_score(true, part[f'score_{i}'].argmax(1), labels=[0,1,2],
                                                       average='macro', zero_division=0)) for i in range(10)])
                validations.append(digest(path))
            average = np.mean(direction_scores, axis=0)
            best = int(np.flatnonzero(np.isclose(average, average.max(), atol=1e-12, rtol=0))[-1])
            lock = dict(source=sources, normalization=NORM, head='score', selected_epoch=best,
                        selected_alpha=float(ALPHAS[best]), alpha_grid=ALPHAS.tolist(),
                        source_macro_f1=average.tolist(), per_direction_macro_f1=direction_scores,
                        validation_sha256=validations, selection='equal-source Macro-F1, stronger alpha on ties')
            dump(folder / 'source_lock.json', lock)
            training_scores(wave, groups, train, target, visible.stage_code, seed, (best,), folder / 'outer.npz', wave_sha)
            print('Outer scores sealed', dataset, held, seed, f'alpha={ALPHAS[best]:.6g}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', nargs='+', choices=list(SETS), default=['PHM', 'M2'])
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads, user_api='blas'):
        for dataset in args.dataset:
            run(dataset, args.seeds)
