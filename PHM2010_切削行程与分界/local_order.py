"""Learn the fine order of nearby cuts from measured donor wear, with fixed stage counts."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata


def ranks(x):
    return (rankdata(x,axis=0,method='average')-.5)/len(x)


def design(x,h):
    # Locations in the coarse trajectory are available from the sensor on both
    # domains. Remove its smooth trend to learn only differences between nearby cuts.
    rank = ranks(x)
    order = np.argsort(h,kind='stable')
    smooth = gaussian_filter1d(rank[order],12.,axis=0,mode='nearest')[np.argsort(order)]
    residual = rank-smooth
    scale = np.maximum(np.sqrt(np.mean(residual**2,axis=0)),.006)
    return np.clip(residual/scale,-5.,5.)


def pairs(h):
    order = np.argsort(h,kind='stable')
    steps=(1,3,7,13,24)
    return np.concatenate([order[:-k] for k in steps]),np.concatenate([order[k:] for k in steps])


def fit(inputs,target):
    # Each source participates with the same number of actually measured cuts.
    source = []
    quality = []
    for z,h,wear in inputs:
        a = design(z,h)
        i,j = pairs(h)
        x = a[j]-a[i]
        y = ranks(wear)-h
        y = y[j]-y[i]
        scale = np.maximum(np.sqrt(np.sum(x**2,axis=0)*np.dot(y,y)),1.e-8)
        quality.append((x.T@y)/scale)
        source.append((x,y,(h[i]+h[j])*.5))
    corr = np.stack(quality)
    valid = np.maximum(np.min(corr*np.sign(corr.mean(0)),axis=0),0.)
    selected = np.argsort(valid,kind='stable')[-min(len(valid),36):]
    data = np.vstack([x[:,selected] for x,_,_ in source])
    output = np.concatenate([y for _,y,_ in source])
    pos = np.concatenate([m for _,_,m in source])
    z,h = target
    tgt = design(z,h)[:,selected]
    corrections = {}
    for mode in ('pooled','local'):
        centers = [.5] if mode=='pooled' else [.1,.3,.5,.7,.9]
        smooth = np.ones((len(tgt),1)) if mode=='pooled' else np.exp(-.5*((h[:,None]-centers)/.15)**2)
        smooth /= smooth.sum(1,keepdims=True)
        scores = []
        for c in centers:
            weight = np.ones(len(data)) if mode=='pooled' else np.exp(-.5*((pos-c)/.15)**2)
            weight /= weight.sum()
            gram = data.T@(weight[:,None]*data)
            coef = np.linalg.solve(gram+.25*np.eye(len(selected)),data.T@(weight*output))
            scores.append(tgt@coef)
        delta = (smooth*np.stack(scores,axis=1)).sum(1)
        # A long-range error remains the responsibility of the common trajectory.
        corrections[mode] = np.clip(delta,-.08,.08)
    return corrections


def ordering_loss(proposed, wear):
    # Every term is a true optical ordering question on a held source cutter. Give
    # each part of its lifetime equal influence, independent of the three class sizes.
    w = ranks(wear)
    i,j = np.triu_indices(len(w),1)
    diff = w[j]-w[i]
    eligible = (abs(diff)<=.10)&(abs(diff)>1.e-9)
    sign = np.sign(diff*(proposed[j]-proposed[i]))
    wrong = (1.-sign)*.5
    mid = (w[i]+w[j])*.5
    bucket = np.minimum((mid*6).astype(int),5)
    return float(np.mean([wrong[eligible&(bucket==k)].mean() for k in range(6)]))


def choose(records):
    keys = list(records[0])
    risks = np.array([[v[k] for k in keys] for v in records])
    # Constrain a deterioration on either observed source smaller than one
    # percent of local pair comparisons. Prefer the baseline for exact ties.
    admit = np.flatnonzero((risks-risks[:,[0]]).max(0)<=.01)
    loss = .5*(risks.mean(0)+risks.max(0))
    best = int(admit[np.argmin(loss[admit])])
    return keys[best],dict(keys=keys,source_inversion_losses=risks.tolist(),selected=keys[best])


def allocate(labels,new_score,old_score,means):
    # Resolve a tied estimated wear level by measured force components. The
    # sample's position in a file list is never a tie-breaker.
    assert len(np.unique(np.column_stack((new_score,old_score,means)),axis=0))==len(labels)
    order = np.lexsort((means[:,2],means[:,1],means[:,0],old_score,new_score))
    counts = np.bincount(labels,minlength=3)
    assigned = np.empty_like(labels)
    assigned[order] = np.repeat(np.arange(3),counts)
    np.testing.assert_array_equal(np.bincount(assigned,minlength=3),counts)
    return assigned
