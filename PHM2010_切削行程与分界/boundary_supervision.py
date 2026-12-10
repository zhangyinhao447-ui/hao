"""Select and fit signal features against one optical bend at a time."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

import damage
import history_calibration as hist
from incumbent import ce


def orthogonal(x, nuisance):
    centered = nuisance - np.mean(nuisance, axis=0)
    q, s, _ = np.linalg.svd(centered, full_matrices=False)
    q = q[:, s > max(float(s.max()), 1.) * 1.e-8]
    x = x - np.mean(x, axis=0)
    return x - q @ (q.T @ x)


def select_columns(donors, ys, boundary, control):
    slopes = []
    for x, values in zip(donors, ys):
        y = values[:, boundary]
        if control:
            nuisance = values[:, [1-boundary]]
            x = orthogonal(x, nuisance)
            y = orthogonal(y[:, None], nuisance)[:, 0]
        slopes.append(damage.correlation(x, y))
    corr = np.stack(slopes)
    reliable = np.minimum(np.abs(corr).mean(0), np.maximum((corr * np.sign(corr.mean(0))).min(0), 0.))
    return np.argsort(reliable, kind='stable')[-min(80, len(reliable)):]


def estimate(donors, dest, ys, boundary, control):
    cols = select_columns(donors, ys, boundary, control)
    x = np.vstack(donors)[:,cols]
    med = np.median(x, axis=0)
    lo, hi = np.quantile(x, [.09, .91], axis=0)
    x = hist.normalized_matrix(x, med, np.maximum(hi-lo, 1.e-6))
    target = hist.normalized_matrix(dest[:,cols], med, np.maximum(hi-lo, 1.e-6))
    weight = np.ones(len(x))
    weight[::len(donors[0])] = 12.
    weight /= weight.sum()
    y = np.vstack(ys)
    # Share the optical-bend-specific subspace between its duration and the wear curve.
    xm, ym = weight @ x, weight @ y
    x = x - xm
    target = target - xm
    gram = x @ x.T / x.shape[1]
    cross = target @ x.T / x.shape[1]
    result = {}
    for reg in (.002, .035):
        coef = np.linalg.solve(gram + np.diag(reg/weight), y - ym)
        p = ym + cross @ coef
        curves = PchipInterpolator(np.linspace(0.,1.,21), p[:,2:].T)(np.linspace(0.,1.,315))
        knots = ce.geometry(315)[-1][np.argmax(ce.projection(curves), axis=0)]
        result[f'{reg}/stage'] = np.clip(p[:,boundary], 0., 1.)
        result[f'{reg}/curve'] = knots[:,boundary]
    return result


def proposals(x, table, ids, ref):
    ranges = hist.schedules(len(ids))
    donors, ys = [], []
    for _, g in table.groupby('tool', sort=True):
        g = g.sort_values('run')
        donors.append(hist.describe(x[g.signal_row.to_numpy()], ranges))
        ys.append(hist.labels(g.wear.to_numpy()))
    target = hist.describe(x[ids][np.argsort(ref['ht'], kind='stable')], ranges)
    result = {}
    for group in ('amplitude','shape'):
        mats = [v[group] for v in donors]
        for control, name in [(False,'per_boundary'),(True,'partial')]:
            outputs = [estimate(mats,target[group],ys,j,control) for j in (0,1)]
            for config in outputs[0]:
                result[f'{name}/{group}/{config}'] = np.column_stack([o[config] for o in outputs])
    return result


def local_contrasts(x, h):
    order = np.argsort(h, kind='stable')
    x = x[order].mean(1)
    smooth = gaussian_filter1d(x, 4., axis=0, mode='nearest')
    n = len(smooth)
    i = np.arange(n)
    features = []
    for width in (12, 24):
        left, right = smooth[np.maximum(i-width, 0)], smooth[np.minimum(i+width, n-1)]
        features.extend((right-left, right+left-2*smooth))
    z = np.column_stack(features)
    lo, md, hi = np.quantile(z[32:-32], [.12, .5, .88], axis=0)
    return np.clip((z-md)/np.maximum(hi-lo,1.e-6),-4.,4.)


def support(x, table, f):
    patterns = []
    for _, g in table.groupby('tool', sort=True):
        ids = np.flatnonzero(table.tool.to_numpy() == g.tool.iloc[0])
        z = local_contrasts(x[g.signal_row.to_numpy()], f.ref['hs'][ids])
        points = np.array([(g.stage_code == 0).sum(), (g.stage_code < 2).sum()])
        patterns.append(np.stack([z[t-4:t+5].mean(0) for t in points]))
    signatures = np.stack(patterns)
    sign = np.sign(signatures.mean(0))
    weight = np.maximum(np.min(signatures*sign, axis=0), 0.)**2
    weight /= np.maximum(weight.sum(1, keepdims=True), 1.e-9)
    query = local_contrasts(x[f.ids], f.ref['ht'])
    score = query @ (weight*sign).T
    med = np.median(score[32:-32], axis=0)
    return (score-med)/np.maximum(np.median(abs(score[32:-32]-med),axis=0),.04)
