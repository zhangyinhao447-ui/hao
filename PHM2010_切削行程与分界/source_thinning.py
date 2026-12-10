"""Counter the narrow donor stage durations using subsets of genuine measured cuts."""
from itertools import product

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

import history_calibration as hist
from incumbent import ce


def profiles(labels, policy):
    n = len(labels)
    by = np.array_split(np.arange(n), 3) if policy == 'thirds' else [np.flatnonzero(labels == j) for j in range(3)]
    # An equal observation rate in all three intervals gives the reference history.
    # Keep one maximal rate in every other combination to avoid replicated shapes.
    result = [np.arange(n)]
    for rates in product((.25, .50, .75, 1.), repeat=3):
        if max(rates) != 1. or min(rates) == 1.:
            continue
        pieces = []
        for indices, rate in zip(by, rates):
            select = np.rint(np.linspace(0, len(indices) - 1, max(2, round(rate * len(indices))))).astype(int)
            pieces.append(indices[select])
        keep = np.sort(np.concatenate(pieces))
        assert len(keep) == len(np.unique(keep))
        result.append(keep)
    return result


def measured_targets(wear, masks):
    n = len(wear)
    t = np.linspace(0., 1., n)
    # Interpolate only the optical response to apply the unchanged normalized
    # optical grid. Signal features and classifier training records remain measured.
    curves = np.stack([np.interp(t, np.linspace(0., 1., len(k)), wear[k]) for k in masks])
    grid = ce.geometry(n)[-1]
    best = grid[np.argmax(ce.projection(curves.T), axis=0)]
    knots = np.rint(n * best).astype(int)
    cuts = np.take_along_axis(curves, knots, axis=1)
    fractions = (curves[:, :, None] < cuts[:, None, :]).mean(1)
    norm = (curves - curves.min(1)[:, None]) / np.maximum(np.ptp(curves, axis=1)[:, None], 1.e-5)
    return np.column_stack((fractions, norm[:, np.rint(np.linspace(0, n-1, 21)).astype(int)]))


def describe(x, masks, progress=None):
    rows = []
    for ids in masks:
        if progress is not None:
            ids = ids[np.argsort(progress[ids], kind='stable')]
        vals = x[ids]
        seq = gaussian_filter1d(vals.mean(1), max(1., len(vals) / 78.), axis=0, mode='nearest')
        indices = np.rint(np.linspace(0, len(vals) - 1, 13)).astype(int)
        z = seq[indices]
        first, last = z[:2].mean(0), z[-2:].mean(0)
        abs_levels = np.stack((first, last, last-first, z[3], z[6], z[9]))
        scale = np.maximum(np.ptp(z, axis=0) + .5 * np.median(abs(vals[:, 0] - vals[:, 1]), axis=0), 1.e-5)
        shape = (z - first - np.linspace(0., 1., 13)[:, None] * (last - first)) / scale
        rows.append((abs_levels.ravel(), shape.ravel()))
    return {k: np.stack(v) for k, v in zip(('amplitude', 'shape'), zip(*rows))}


def predict(source, test, ys):
    n = 315
    bank = {}
    for desc in ('amplitude', 'shape'):
        vals = hist.regress([x[desc] for x in source], test[desc], ys)
        for name, flat in vals.items():
            p = flat.reshape(len(test[desc]), -1)
            bank[f'{desc}/{name}/stage'] = np.clip(p[:, :2], 0., 1.)
            curves = PchipInterpolator(np.linspace(0, 1, 21), p[:, 2:].T)(np.linspace(0, 1, n))
            bank[f'{desc}/{name}/curve'] = ce.geometry(n)[-1][np.argmax(ce.projection(curves), axis=0)]
    return bank


def risk(bank, masks, actual, prior_labels):
    baseline = np.stack([np.mean(prior_labels[i, None] < np.array([1, 2]), axis=0) for i in masks])
    result = {}
    def loss(q):
        err = abs(q - actual)
        return np.stack((err[0], err[1:].mean(0)))
    result['base', 0.] = loss(baseline)
    for k, vals in bank.items():
        for step in (.25, .5, .75, 1.):
            result[k, step] = loss((1. - step) * baseline + step * vals)
    return result
