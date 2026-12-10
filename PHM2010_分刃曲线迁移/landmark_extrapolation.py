"""Estimate wear-knot shifts from relative tooth response timing on measured donors."""
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from sklearn.isotonic import isotonic_regression

import curve_evidence as ce
from flute_history import match, track


SUBSETS = [group for size in (1, 2, 3) for group in combinations(range(3), size)]


def landmarks(curves):
    """Use the relative timing of movement, independently of a channel's units or sign."""
    sm = gaussian_filter1d(median_filter(curves, size=(5, 1), mode='nearest'), 5, axis=0, mode='nearest')
    n = len(sm)
    change = np.median(sm[-20:], axis=0) - np.median(sm[:20], axis=0)
    oriented = sm * np.where(change >= 0., 1., -1.)
    rows = np.arange(n, dtype=float)
    crossing, growth = [], []
    for signal in oriented.T:
        mono = isotonic_regression(signal, increasing=True)
        low, high = np.mean(mono[:8]), np.mean(mono[-8:])
        if high - low < 1e-6:
            crossing.extend(n * np.array([.2, .4, .6, .8]))
        else:
            crossing.extend(np.searchsorted(mono, low + (high - low) * np.array([.2, .4, .6, .8])))
        speed = np.abs(np.gradient(signal))
        # Interior trimming keeps the curve's first and last observed load from
        # becoming artificial growth peaks under smoothing.
        speed[:8] = speed[-8:] = 0.
        cumulative = np.cumsum(speed) / max(np.sum(speed), 1e-8)
        growth.extend(np.interp([.25, .5, .75], cumulative, rows))
    return {'level': np.array(crossing), 'variation': np.array(growth),
            'combined': np.r_[crossing, growth]}


def descriptors(z):
    # Magnitude, peak, RMS axes, phase-synchronous load and direction. The mean
    # over all three teeth is invariant to their unknown flute numbering.
    return [landmarks(z[:, group, :].mean(axis=1)) for group in SUBSETS]


def optical_knots(curve):
    score = ce.projection(curve[:, None]).ravel()
    return len(curve) * ce.location(score)


def donor(raw, h, optical, exposure):
    measured, order = track(raw, h)
    permutations, weights = match(measured, optical[order])
    chronological = np.argsort(exposure, kind='stable')
    chronological_widths = optical[chronological]
    bounds = []
    for group in SUBSETS:
        # Average the inferred knot locations, integrating out the unknown
        # blade assignment; convex weighting applies to the donor supervision.
        widths = [chronological_widths[:, np.asarray(p)[list(group)]].mean(1) for p in permutations]
        bounds.append(np.average([optical_knots(w) for w in widths], axis=0, weights=weights))
    return descriptors(measured), np.stack(bounds)


def estimates(sources, destination):
    predictions = {}
    for family in destination:
        basis, truth = [], []
        source_features, source_knots = [], []
        for features, observed in sources:
            x = np.stack([v[family] for v in features]); y = observed
            source_features.append(x[-1]); source_knots.append(y[-1]); basis.append(x[:-1]-x[-1]); truth.append(y[:-1]-y[-1])
        center = np.mean(source_features, axis=0); intercept = np.mean(source_knots, axis=0)
        if len(sources) > 1:
            # Also use actual between-cutter differences; they are an independent
            # observation of the effect that must transfer to an unseen cutter.
            basis.append(np.sqrt(3.)*(np.stack(source_features)-center)); truth.append(np.sqrt(3.)*(np.stack(source_knots)-intercept))
        x = np.vstack(basis); y = np.vstack(truth)
        scale = np.maximum(np.sqrt(np.mean(x*x, axis=0)), 10.)
        x = x / scale; test = (destination[family]-center) / scale
        kernel = x @ x.T / x.shape[1]; k = test @ x.T / x.shape[1]
        for penalty in (.2, 1.):
            beta = np.linalg.solve(kernel + penalty*np.eye(len(kernel)), y)
            predictions[f'{family}/{penalty}'] = intercept + k @ beta
    return predictions
