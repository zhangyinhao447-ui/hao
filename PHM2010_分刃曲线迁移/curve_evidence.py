"""Predict change points of a new, unordered cutter using curve shapes learned on donors."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'PHM2010_迁移诊断与修正'
sys.path.insert(0, str(OLD))
from ordinal import sensor_summary, ranks, center_scale


def views(means, orders, teeth, tensor):
    harmonic = sensor_summary(means, orders)
    teeth = np.asarray(teeth, float)
    magnitude = np.maximum(abs(teeth).mean(1), 1e-7)
    tooth = np.column_stack((teeth.reshape(len(teeth), -1), teeth.mean(1),
                             teeth[:, 2] - teeth[:, 0], (teeth[:, 2] - teeth[:, 0]) / magnitude))
    angles = tensor[:, :, :, -1].reshape(len(teeth), 3, 3, 22)
    profile = np.column_stack((angles[..., ::3].reshape(len(teeth), -1),
                               (angles[:, :, 2, ::3] - angles[:, :, 0, ::3]).reshape(len(teeth), -1)))
    return dict(orders=harmonic, tooth=np.column_stack((means, tooth)),
                joint=np.column_stack((harmonic, tooth, profile)))


def health(sources, target, ticks):
    """The only supervision here is donor exposure. There is no time input at inference."""
    families = ('orders', 'tooth', 'joint')
    out = []
    for family in families:
        xs = [ranks(a[family]) - .5 for a in sources]
        xt = ranks(target[family]) - .5
        ys = [ranks(t) - .5 for t in ticks]
        corr = np.stack([(y @ x) / np.maximum(np.linalg.norm(y) * np.linalg.norm(x, axis=0), 1e-8)
                         for x, y in zip(xs, ys)])
        direction = np.sign(corr.mean(0))
        weight = np.maximum((corr * direction).min(0), 0.) ** 4
        coef = direction * weight / max(weight.sum(), 1e-9)
        mdl = Ridge(alpha=10., solver='cholesky').fit(np.vstack(xs), np.concatenate(ys))
        out.append([.65 * ranks(z @ coef) + .35 * ranks(mdl.predict(z)) for z in [*xs, xt]])
    return [ranks(np.mean(z, axis=0)) for z in zip(*out)]


@lru_cache(maxsize=2)
def geometry(n):
    u = np.linspace(0., 1., n)
    time = np.column_stack((np.ones(n), u))
    loc = np.arange(40, n-40+1, 4)
    pairs = np.array([(i, j) for i, j in combinations(range(len(loc)), 2) if loc[j]-loc[i]>=40])
    bend = np.maximum(u[:, None] - u[loc], 0.)
    ortho, _ = np.linalg.qr(time)
    bend -= ortho @ (ortho.T @ bend)
    bend /= np.linalg.norm(bend, axis=0)
    i, j = pairs.T
    corr = np.einsum('nt,nt->t', bend[:, i], bend[:, j])
    return ortho, bend, i, j, corr, loc[pairs] / n


def projection(seq):
    """Normalized explanatory power of each admissible pair of breakpoints beyond a straight line."""
    q, b, i, j, r, _ = geometry(len(seq))
    a = seq - q @ (q.T @ seq)
    a /= np.maximum(np.linalg.norm(a, axis=0), 1e-8)
    p = b.T @ a
    left, right = p[i], p[j]
    return np.maximum((left**2 + right**2 - 2*r[:, None]*left*right) / (1-r[:, None]**2), 0.)


def shape(x):
    x = center_scale(x)
    # Suppress individual impulse spikes without flattening the initial or terminal bend.
    return gaussian_filter1d(median_filter(x, size=(5,1), mode='nearest'), 3., axis=0, mode='nearest')


def ordered(h, data):
    # Tied observable states share the same mean descriptor, independent of input order.
    order = np.argsort(h, kind='stable')
    _, start, sizes = np.unique(h[order], return_index=True, return_counts=True)
    sorted_data = np.repeat(np.add.reduceat(data[order], start, axis=0) / sizes[:, None], sizes, axis=0)
    return shape(sorted_data)


def normalize_surface(s):
    return (s - np.mean(s, axis=0)) / np.maximum(np.std(s, axis=0), .025)


def source_warps(n):
    u = np.linspace(0., 1., n)
    for left, right, curvature in [(0,1,0),(0,.92,0),(.08,1,0),(.04,.96,0),
                                   (0,1,-.32),(0,1,.32),(0,1,-.60),(0,1,.60),
                                   (.04,1,-.30),(0,.96,.30),(0,1,.42j),(0,1,-.42j)]:
        if isinstance(curvature, complex):
            w = u + curvature.imag*np.sin(2*np.pi*u)/(2*np.pi)
        else:
            w = u + curvature*u*(1-u)
        yield np.clip((left+(right-left)*w)*(n-1),0,n-1)


def resample(a, w):
    lo = w.astype(int)
    hi = np.minimum(lo+1,len(a)-1)
    return a[lo] + (a[hi]-a[lo])*(w-lo)[:,None]


def residual(z):
    q = geometry(len(z))[0]
    rr = z - q @ (q.T @ z)
    return rr / np.maximum(np.sqrt(np.mean(rr**2, axis=0)), .03)


def location(values):
    return geometry(315)[-1][int(np.argmax(values))]


def fit_family(a, b, measured, blade_widths):
    # Supervision: actual measured VB at its actual source exposure. Both the target
    # projection and its abscissa come from anonymous forces only.
    y = [np.asarray(w,float).reshape(-1,1) for w in measured]
    all_inputs, all_targets = [], []
    for z, wear in zip(a,y):
        for warp in source_warps(len(z)):
            x = normalize_surface(projection(resample(z,warp)))
            v = normalize_surface(projection(resample(wear,warp)))
            all_inputs.append(x.astype(np.float32)); all_targets.append(v.ravel())
    X, Y = np.vstack(all_inputs).astype(float), np.concatenate(all_targets)
    Xt = normalize_surface(projection(b))
    # Candidate regularizers are locked by reciprocal cutter validation, alongside
    # an independent residual-curve regression and nonnegative signature matching.
    gram, xy = (X.T @ X) / len(X), (X.T @ Y) / len(X)
    direct = []
    for alpha in (.2, 2., 12.):
        coef = np.linalg.solve(gram+np.eye(len(xy))*alpha,xy)
        direct.append(location(Xt @ coef))
    stable = []
    for z, wear in zip(a,y):
        zscores = normalize_surface(projection(z))
        wscore = normalize_surface(projection(wear)).ravel()
        stable.append(wscore @ zscores / len(zscores))
    weight = np.maximum(np.min(stable,axis=0),0.)**6
    matched = location(Xt @ (weight / max(weight.sum(),1e-8)))
    # Joint regression includes separately measured flute widths as auxiliary
    # responses. No correspondence between a physical flute ID and a force ridge is assumed.
    x = np.vstack([residual(z) for z in a]); test = residual(b)
    multi = [np.column_stack((w, np.sort(f,axis=1))) for w,f in zip(y,blade_widths)]
    m = np.vstack([residual(z) for z in multi])
    ridge = Ridge(alpha=4.*len(x)/100,fit_intercept=False,solver='cholesky').fit(x,m)
    curves = ridge.predict(test)
    predicted = projection(curves)
    latent = location(.65*predicted[:,0]+.35*predicted[:,1:].mean(1))
    return dict(zip(('structured','regularized','pooled','positive','latent'),[*direct,matched,latent]))


def estimate(sources,target,times,wear,flutes):
    h = health(sources,target,times)
    summaries = {}
    for family in ('orders','tooth','joint'):
        seq=[ordered(v,s[family]) for v,s in zip(h,[*sources,target])]
        opts=fit_family(seq[:-1],seq[-1],wear,flutes)
        for key,val in opts.items():summaries[(family,key)]=val
    for key in ('structured','regularized','pooled','positive','latent'):
        summaries[('ensemble',key)]=np.median([summaries[(f,key)] for f in ('orders','tooth','joint')],axis=0)
    summaries[('ensemble','consensus')]=np.median(np.stack(list(summaries.values())),axis=0)
    return h,summaries
