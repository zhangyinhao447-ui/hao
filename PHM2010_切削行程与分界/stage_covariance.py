"""Compare stage-specific fluctuations in a common source-fitted Tucker coordinate system."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def innovations(data, progress):
    # Use the same observable ranking on each donor and on the anonymous cutter.
    order = np.argsort(progress, kind='stable')
    x = np.asarray(data[order], dtype=float)
    z = x - gaussian_filter1d(x, 9., axis=0, mode='nearest')
    middle = np.median(z, axis=0)
    scale = np.quantile(abs(z - middle), .75, axis=0)
    z = np.clip((z - middle) / np.maximum(scale, 1.e-5), -4., 4.)
    return z[np.argsort(order)]


def covariance(x):
    return x.T @ x / len(x)


def common_projection(donors, target):
    pooled = np.mean([covariance(x) for x in donors], axis=0)
    value, vector = np.linalg.eigh(pooled)
    use = np.flatnonzero(value > 1.e-6)[-min(9, len(value)):]
    basis = vector[:, use]
    def align(x):
        projected = x @ basis
        eig, rot = np.linalg.eigh(covariance(projected))
        floor = max(.1 * eig.mean(), 1.e-7)
        whitening = (rot / np.sqrt(np.maximum(eig, 0.) + floor)) @ rot.T
        return projected @ whitening
    return [align(x) for x in donors], align(target)


def density_cost(fitted, measured):
    sign, logdet = np.linalg.slogdet(fitted)
    assert (sign > 0).all()
    precision = np.linalg.inv(fitted)
    return logdet + np.einsum('...ij,...ji->...', precision, measured)


def segment_risk(x, starts, ends, template):
    # Opposite interleaved cuts estimate and validate each candidate covariance.
    # No cut is used in both roles for the same predictive likelihood.
    n, dim = x.shape
    scatter = x[:, :, None] * x[:, None, :]
    count, sums = [], []
    for parity in (0, 1):
        member = np.arange(n) % 2 == parity
        pref = np.r_[0, np.cumsum(member)]
        count.append(pref[ends] - pref[starts])
        acc = np.concatenate((np.zeros((1, dim, dim)), np.cumsum(scatter * member[:, None, None], axis=0)))
        sums.append(acc[ends] - acc[starts])
    total = count[0] + count[1]
    observed = (sums[0] + sums[1]) / total[:, None, None]
    result = {'source': total * density_cost(template, observed)}
    for name, reference in [('adapted', template), ('unlabelled', np.eye(dim))]:
        cost = np.zeros(len(starts))
        for tr, va in ((0, 1), (1, 0)):
            mass = 2 * dim
            fit = (sums[tr] + mass * reference) / (count[tr][:, None, None] + mass)
            cost += count[va] * density_cost(fit, sums[va] / count[va][:, None, None])
        result[name] = cost
    return result


def evidence(source, target, table, fold):
    rows = [np.flatnonzero(table.tool.to_numpy() == d) for d in sorted(table.tool.unique())]
    residuals = [innovations(source[i], fold.ref['hs'][i]) for i in rows]
    ordered = np.argsort(fold.ref['ht'], kind='stable')
    train, query = common_projection(residuals, innovations(target, fold.ref['ht'])[ordered])
    labels = table.stage_code.to_numpy()
    ends = np.column_stack((np.zeros(len(fold.knots), int), fold.knots, np.full(len(fold.knots), len(query))))
    all_risk = {}
    for j in (0, 1, 2):
        by_donor = [covariance(x[labels[i] == j]) for x, i in zip(train, rows)]
        template = .82 * np.mean(by_donor, axis=0) + .18 * np.eye(query.shape[1])
        intervals, inverse = np.unique(ends[:, j:j + 2], axis=0, return_inverse=True)
        local = segment_risk(query, intervals[:, 0], intervals[:, 1], template)
        for name, cost in local.items():
            all_risk[name] = all_risk.get(name, 0.) + cost[inverse]
    # Remove the common cost of the complete measured trajectory. Equal weight per
    # target cut avoids favouring an interval merely because it contains more cuts.
    return {k: (v - np.min(v)) / len(query) for k, v in all_risk.items()}
