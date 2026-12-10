"""Predict a new cutter's optical curve and stage durations from its sensor trajectory.

Only calibration uses sub-histories of real source signals and real source wear.
The complete histories at all three outer tests remain untouched.
"""
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

import damage
from incumbent import ce


@lru_cache(maxsize=2)
def schedules(n):
    left = np.rint(np.linspace(0, .28*(n-1), 10)).astype(int)
    right = np.rint(np.linspace(n-1, .72*(n-1), 10)).astype(int)
    return np.stack([np.linspace(a,b,n) for a in left for b in right])


def sample(data, positions):
    lo = positions.astype(int)
    hi = np.minimum(lo+1,len(data)-1)
    weight = (positions-lo)[...,None]
    return (1.-weight)*data[lo]+weight*data[hi]


def labels(w):
    n = len(w)
    group = sample(w[:,None],schedules(n))[...,0]
    values = ce.projection(group.T)
    grid = np.rint(n*ce.geometry(n)[-1]).astype(int)
    knot = grid[np.argmax(values,axis=0)]
    critical = np.take_along_axis(group,knot,axis=1)
    counts = np.mean(group[:,:,None]<critical[:,None,:],axis=1)
    fractions = (group-group.min(1)[:,None])/np.maximum(np.ptp(group,axis=1)[:,None],1.e-5)
    selected = np.rint(np.linspace(0,n-1,21)).astype(int)
    return np.column_stack((counts,fractions[:,selected]))


def describe(x, ranges):
    # Thirteen signal states are computed for every genuine source sub-history.
    # Whole-cutter offsets and spans carry information distinct from normalized shape.
    n = len(x)
    sm = gaussian_filter1d(x.mean(1), 4., axis=0, mode='nearest')
    nodes = np.rint(np.linspace(0,n-1,13)).astype(int)
    levels = sample(sm, ranges[:,nodes])
    first = levels[:,:2].mean(1)
    last = levels[:,-2:].mean(1)
    delta = last-first
    variability = np.median(abs(x[:,0]-x[:,1]),axis=0)
    scale = np.maximum(np.ptp(levels,axis=1)+.5*variability[None,:],1.e-5)
    trend = first[:,None,:]+np.linspace(0.,1.,13)[None,:,None]*delta[:,None,:]
    shape = (levels-trend)/scale[:,None,:]
    absolute = np.stack((first,last,delta,levels[:,3],levels[:,6],levels[:,9]),axis=1)
    return {'shape':shape.reshape(len(levels),-1),'amplitude':absolute.reshape(len(levels),-1)}


def normalized_matrix(a, mid, scale):
    return np.clip((a-mid)/scale,-6.,6.)


def regress(raw, destination, targets):
    # Channel stability and contrasts are estimated on measured donor histories.
    # The two genuinely different tools, when available, receive equal weight.
    responses = []
    for a, y in zip(raw,targets):
        responses.append(np.stack([damage.correlation(a,y[:,j]) for j in (0,1)],axis=1))
    slopes = np.stack(responses)
    reliability = np.maximum(np.min(slopes*np.sign(slopes.mean(0)),axis=0),0.).max(1)
    keep = np.argsort(reliability,kind='stable')[-min(len(reliability),128):]
    joined = np.vstack(raw)[:,keep]
    mid = np.median(joined,axis=0)
    scale = np.maximum(np.quantile(joined,.91,axis=0)-np.quantile(joined,.09,axis=0),1.e-6)
    X = normalized_matrix(joined,mid,scale)
    target = normalized_matrix(destination[:,keep],mid,scale)
    weight = np.ones(len(X))
    for offset in range(0,len(X),len(raw[0])):
        weight[offset] = 12.
    weight /= weight.sum()
    Y = np.vstack(targets)
    mu = np.sum(weight[:,None]*Y,axis=0)
    K = X@X.T/X.shape[1]
    kt = target@X.T/X.shape[1]
    distance = cdist(X,X,'sqeuclidean')/X.shape[1]
    dist_t = cdist(target,X,'sqeuclidean')/X.shape[1]
    length = max(np.quantile(distance,.60),.01)
    predictions = {}
    for kernel, train, val in [('linear',K,kt),('mixed',.6*K+.4*np.exp(-distance/length),.6*kt+.4*np.exp(-dist_t/length))]:
        # Center the kernel using the donor weights so that the intercept is
        # unpenalized even when a new cutter is outside the donors' amplitude range.
        train_center = weight@train
        train = train-train_center[None,:]-train_center[:,None]+weight@train_center
        val = val-train_center[None,:]-(val@weight)[:,None]+weight@train_center
        for reg in (.002,.035):
            coef = np.linalg.solve(train+np.diag(reg/weight),Y-mu)
            predictions[f'{kernel}/{reg}'] = (mu+val@coef).ravel()
    return predictions


def estimate(x, table, ids, ref):
    n = len(ids)
    source = []
    targets = []
    for _, group in table.groupby('tool',sort=True):
        group = group.sort_values('run',kind='stable')
        source.append(describe(x[group.signal_row.to_numpy()],schedules(n)))
        observed = labels(group.wear.to_numpy())
        actual = np.mean(group.stage_code.to_numpy()[:,None] < np.array([1,2])[None,:],axis=0)
        np.testing.assert_allclose(observed[0,:2],actual,rtol=0,atol=1.e-10)
        targets.append(observed)
    destination = describe(x[ids][np.argsort(ref['ht'],kind='stable')],schedules(n)[:1])
    pred = {}
    reports = {}
    for key in ('shape','amplitude'):
        values = regress([v[key] for v in source],destination[key],targets)
        for estimator, y in values.items():
            knots = np.rint(ce.geometry(n)[-1][np.argmax(ce.projection(
                PchipInterpolator(np.linspace(0,1,21),y[2:])(np.linspace(0,1,n))[:,None]).ravel())]*n)/n
            pred[f'{key}/{estimator}/stage'] = y[:2]
            pred[f'{key}/{estimator}/curve'] = knots
            reports[f'{key}/{estimator}'] = dict(boundaries=y[:2].tolist(),fitted_knots=knots.tolist(),
                                                  relative_wear=y[2:].tolist())
    for criterion in ('stage','curve'):
        pred['consensus/'+criterion] = np.median([v for k,v in pred.items() if k.endswith('/'+criterion)],axis=0)
    return pred,reports
