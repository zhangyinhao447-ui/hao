"""Score candidate target breakpoints by transferring their provisional labels back to real donors."""
from functools import lru_cache

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

import cohort_timing
import damage
from incumbent import ce


@lru_cache(maxsize=2)
def bags(n):
    w,_ = cohort_timing.schedules(n)
    pos = np.arange(n)/(n-1)
    local = np.exp(-.5*((pos[None,:]-np.linspace(.02,.98,32)[:,None])/.065)**2)
    local /= local.sum(1,keepdims=True)
    return np.vstack((w,local))


def normalize(data):
    lo,med,hi = np.quantile(data,[.1,.5,.9],axis=0)
    return med,np.maximum(hi-lo,1.e-6)


def materials(x,table,ids,ref,mode):
    rows = table.signal_row.to_numpy()
    src = []
    truth = []
    for idx in ref['source_rows']:
        order = np.argsort(ref['hs'][idx],kind='stable')
        src.append(x[rows[idx]][order])
        truth.append(table.stage_code.to_numpy()[idx][order])
    tgt = x[ids][np.argsort(ref['ht'],kind='stable')]
    raw = [v.mean(1) for v in [*src,tgt]]
    observed = []
    common = normalize(np.vstack(raw[:-1]))
    for z in raw:
        mid,span = normalize(z) if mode=='relative' else common
        z = np.clip((z-mid)/span,-6.,6.)
        z = gaussian_filter1d(z,2.,axis=0,mode='nearest')
        observed.append(z)
    return observed[:-1],observed[-1],truth


def bayes_prediction(x,t,y,regularizer):
    # Multiple RHS fit a separate reverse regressor for every possible target
    # boundary in one solve. Only hypothetical target ranks enter these RHS.
    p = x.shape[1]
    dist = cdist(x,x,'sqeuclidean')/p
    d = max(np.quantile(dist,.70),.02)
    k = .75*np.exp(-dist/d)+.25*x@x.T/p
    kt = .75*np.exp(-cdist(t,x,'sqeuclidean')/(p*d))+.25*t@x.T/p
    avg = k.mean(0)
    k = k-avg[None,:]-avg[:,None]+avg.mean()
    kt = kt-avg[None,:]-kt.mean(1,keepdims=True)+avg.mean()
    center = y.mean(0)
    return np.clip(center+kt@solve(k+regularizer*np.eye(len(k)),y-center,assume_a='pos',
                                    check_finite=False),0.,1.)


def risk(src,tx,truth,boundary,locations):
    sign = []
    for a,y in zip(src,truth):
        v = (y<boundary).astype(float)
        sign.append(damage.correlation(a,v))
    cc = np.stack(sign)
    reliable = np.maximum((cc*np.sign(cc.mean(0))).min(0),0.)
    columns = np.argsort(reliable,kind='stable')[-min(58,len(reliable)):]
    s = [z[:,columns] for z in src]
    t = tx[:,columns]
    hypotheses = (np.arange(len(t))[:,None]<locations[None,:]).astype(float)
    W = bags(len(t))
    responses = [((y<boundary).astype(float)) for y in truth]
    # Reverse predictions are checked at corresponding SOURCE-record identities.
    single = bayes_prediction(t,np.vstack(s),hypotheses,1.7)
    by_source = np.split(single,len(s))
    forward = []
    fractions = []
    for p,y in zip(by_source,responses):
        error = (p-y[:,None])**2
        balanced = np.mean([np.mean(error[y==v],axis=0) for v in (0,1)],axis=0)
        forward.append(.60*error.mean(0)+.40*balanced)
        fractions.append(np.mean((W@(p-y[:,None]))**2,axis=0))
    # A second reverse regressor uses entire collections of unchanged real cuts.
    def embed(a):
        return W@np.column_stack((a,np.tanh(a),np.minimum(a**2,12.)))
    sy = [W@y for y in responses]
    target_hist = embed(t)
    center,spread = normalize(target_hist)
    tr = np.clip((target_hist-center)/spread,-5,5)
    test = np.vstack([np.clip((embed(z)-center)/spread,-5,5) for z in s])
    bag_pred = np.split(bayes_prediction(tr,test,W@hypotheses,1.2),len(s))
    bag_loss = [np.mean((p-y[:,None])**2,axis=0)+.35*(p[0]-y[0])**2 for p,y in zip(bag_pred,sy)]
    def avg_worst(errors):
        a=np.stack(errors)
        return .5*(a.mean(0)+a.max(0))
    return {'records':avg_worst(forward),'proportions':avg_worst(fractions),'collections':avg_worst(bag_loss)}


def estimate(x,table,ids,ref):
    n=len(ids)
    loc=np.rint(n*ce.geometry(n)[-1]).astype(int)
    positions=[np.unique(loc[:,i]) for i in (0,1)]
    evidence,trace={},{}
    for mode in ('physical','relative'):
        src,t,truth = materials(x,table,ids,ref,mode)
        risks = [risk(src,t,truth,j+1,positions[j]) for j in (0,1)]
        for metric in risks[0]:
            merged = []
            mins = []
            for j in range(2):
                values = risks[j][metric]
                mins.append(int(positions[j][np.argmin(values)]))
                standardized = damage.stable(-values)
                merged.append(np.interp(loc[:,j],positions[j],standardized))
            evidence[mode+'/'+metric] = np.column_stack(merged)
            trace[mode+'/'+metric] = mins
    return evidence,trace
