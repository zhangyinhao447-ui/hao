"""Infer full-history change points consistent with independently predicted sub-histories."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.isotonic import isotonic_regression

import history_calibration as hist
from incumbent import ce


def hat(values, points):
    index = np.arange(points)
    return np.maximum(1.-np.abs(values[...,None]*(points-1)-index),0.)


def reconcile(values, coords):
    # A normalized wear measurement y on [a,b] implies w(t)=(1-y)w(a)+y*w(b).
    n = 33
    beg, end = coords[:,0], coords[:,-1]
    u = np.linspace(0.,1.,values.shape[1])
    t = beg[:,None]+(end-beg)[:,None]*u
    x = hat(t,n)-(1.-values[...,None])*hat(beg,n)[:,None,:]-values[...,None]*hat(end,n)[:,None,:]
    # Endpoints of each relative trace carry no information about its shape.
    x = x[:,1:-1]
    weight = np.ones(x.shape[:2])
    weight[0] = 8.
    xx = x.reshape(-1,n)
    base_weight = weight.ravel()/weight.sum()
    w = base_weight.copy()
    second = np.diff(np.eye(n),n=2,axis=0)
    for _ in range(3):
        gram = xx.T@(xx*w[:,None])+.02*(second.T@second)
        z = np.r_[0.,np.linalg.solve(gram[1:-1,1:-1]+1.e-8*np.eye(n-2),-gram[1:-1,-1]),1.]
        residual = abs(xx@z)
        w = base_weight/np.maximum(residual/.035,1.)
    monotone = isotonic_regression(z,increasing=True)
    curve = np.interp(np.linspace(0.,1.,315),np.linspace(0.,1.,n),monotone)
    return curve,float(np.sqrt(np.sum(base_weight*residual**2)))


def infer(estimated, coords, grid):
    # Sub-histories that still contain the transition should extrapolate to
    # the same full-history position. Near the protocol minimum segment width
    # a fitted bend can be a censoring effect, so downweight it.
    start,end = coords[:,0],coords[:,-1]
    predicted = estimated[:,:2]
    full_locations = start[:,None]+predicted*(end-start)[:,None]
    gap = np.minimum.reduce((predicted[:,0],predicted[:,1]-predicted[:,0],1.-predicted[:,1]))
    weight = .1+np.clip((gap-.12)/.08,0.,1.)
    weight[0] *= 8.
    consensus, scatter = [], []
    for j in (0,1):
        m = full_locations[0,j]
        for _ in range(5):
            interior = np.minimum((m-start)/(end-start),(end-m)/(end-start))
            w = weight*(.04+np.clip((interior-.105)/.12,0,1))/np.maximum(abs(full_locations[:,j]-m),.035)
            m = np.average(full_locations[:,j],weights=w)
        consensus.append(float(m))
        scatter.append(float(np.sqrt(np.average((full_locations[:,j]-m)**2,weights=w))))
    curve, error = reconcile(np.clip(estimated[:,2:],-.4,1.4),coords)
    optical = grid[int(np.argmax(ce.projection(curve[:,None])))]
    return {'full':predicted[0],'interior':np.array(consensus),'reconciled':optical},np.array(scatter),error


def estimate(x, table, ids, ref):
    n = len(ids)
    ranges = hist.schedules(n)
    sources, ys = [], []
    for _,g in table.groupby('tool',sort=True):
        g = g.sort_values('run',kind='stable')
        sources.append(hist.describe(x[g.signal_row.to_numpy()],ranges))
        ys.append(hist.labels(g.wear.to_numpy()))
    target = hist.describe(x[ids][np.argsort(ref['ht'],kind='stable')],ranges)
    grid = ce.geometry(n)[-1]
    out = {}
    for descriptor in ('shape','amplitude'):
        pred = hist.regress([a[descriptor] for a in sources],target[descriptor],ys)
        for method,flat in pred.items():
            raw = flat.reshape(len(ranges),23)
            estimates,spread,error = infer(raw,ranges/(n-1),grid)
            for name,v in estimates.items():
                out[f'{descriptor}/{method}/{name}'] = dict(value=v,spread=spread,integrability=error,
                    crop_prediction=raw[:,:2])
    return out


def calibrated(candidates, risks):
    # A donor with marked domain shift carries the same weight as an easier donor.
    # Both boundaries receive separate source risk and target repeatability scores.
    keys = list(candidates)
    values = np.stack([candidates[k]['value'] for k in keys])
    scatter = np.stack([candidates[k]['spread'] for k in keys])
    consistency = np.array([candidates[k]['integrability'] for k in keys])[:,None]
    error = np.stack([risks[k] for k in keys])
    results = {}
    for name,risk in [('source',error),('source_and_repeat',error+.60*scatter+.35*consistency)]:
        w = np.exp(-np.clip((risk-risk.min(0))/.028,0.,40.))
        w /= w.sum(0)
        results[name] = np.sum(values*w,axis=0)
    return results


def source_errors(candidates, optical, observed):
    empirical = hist.labels(optical)[:,:2]
    result = {}
    for k,z in candidates.items():
        rms = np.sqrt(np.mean((z['crop_prediction']-empirical)**2,axis=0))
        result[k] = .55*abs(z['value']-observed)+.45*rms
    return result
