"""Fit the early deceleration and late acceleration separately in a new cutter's signals."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge

import damage
from incumbent import ce


def residual(y, time_basis):
    return y-time_basis@(time_basis.T@y)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1.e-9)


def signals(x, h, q):
    z = x[np.argsort(h,kind='stable')]
    a,b = [gaussian_filter1d(z[:,j],3.,axis=0,mode='nearest') for j in (0,1)]
    ra,rb = unit(residual(a,q)),unit(residual(b,q))
    return unit(ra+rb),np.maximum(np.sum(ra*rb,axis=0),0.)


def source_ratio(w,y,runs):
    o = np.argsort(runs,kind='stable')
    u = np.linspace(0.,1.,len(w))
    positions = [np.flatnonzero(y[o]>=k)[0] for k in (1,2)]
    design = np.column_stack((u**0,u,np.maximum(u[:,None]-u[positions],0.)))
    b = np.linalg.lstsq(design,w[o],rcond=None)[0]
    return float(np.clip(max(b[3],.001)/max(-b[2],.001),1/16,16.))


def calibrated(z,src,ids,ref,q):
    raw = src.signal_row.to_numpy()
    wear = src.wear.to_numpy()
    stages = src.stage_code.to_numpy()
    ac, curves, repeat, ratios = [], [], [], []
    for rows in ref['source_rows']:
        x,r = signals(z[raw[rows]],ref['hs'][rows],q)
        o = np.argsort(ref['hs'][rows],kind='stable')
        true = unit(residual(gaussian_filter1d(wear[rows][o],3.,mode='nearest'),q))
        ac.append(x)
        curves.append(true)
        repeat.append(r)
        ratios.append(source_ratio(wear[rows],stages[rows],src.run.to_numpy()[rows]))
    target,reliability = signals(z[ids],ref['ht'],q)
    corr = np.stack([y@x for x,y in zip(ac,curves)])
    orient = np.where(corr.mean(0)>=0.,1.,-1.)
    weight = np.maximum((corr*orient).min(0),0.)**2
    weight *= np.min(repeat,axis=0)*reliability
    selected = np.argsort(weight,kind='stable')[-min(40,len(weight)):]
    w = weight[selected]+1.e-7
    w /= w.sum()
    x = target[:,selected]*orient[selected]
    mean = x@w
    # A common signed projection and a residual regression give independent
    # estimates of the part of the sensor trajectory associated with optical curvature.
    train = np.vstack([v[:,selected]*orient[selected] for v in ac])
    y = np.concatenate(curves)
    reg = Ridge(alpha=.5*len(ac),fit_intercept=False,solver='cholesky').fit(train,y)
    return {'weighted':unit(mean),'ridge':unit(reg.predict(x))},ratios,float(np.max(weight))


def surfaces(z,src,ids,ref):
    n = len(ids)
    q,b,first,second,corr,loc = ce.geometry(n)
    responses,ratios,reliability = calibrated(z,src,ids,ref,q)
    u = np.linspace(0.,1.,n)
    k = np.arange(40,n-40+1,4)
    lengths = np.linalg.norm(residual(np.maximum(u[:,None]-u[k],0.),q),axis=0)
    independent = np.sqrt(np.maximum(1.-corr*corr,1.e-7))
    out,details = {},{}
    for method,y in responses.items():
        projection = b.T@y
        left,right = projection[first],projection[second]
        # Signed partial correlations. A drop in slope and a rise in slope
        # must be supported after controlling for the other bend.
        drop = -(left-corr*right)/independent
        rise = (right-corr*left)/independent
        positive = .5*(np.maximum(drop,0.)**2+np.maximum(rise,0.)**2)
        balanced = np.maximum(drop,0.)*np.maximum(rise,0.)-.35*(np.minimum(rise,0.)**2+np.minimum(drop,0.)**2)
        score = {'positive':positive,'both_bends':balanced}
        for kind,r in [('source',np.array(ratios)),('free',2.**np.linspace(-4,4,25))]:
            ratio = r[:,None]*lengths[second]/lengths[first]
            merit = (-left+ratio*right)/np.sqrt(np.maximum(1.+ratio**2-2.*ratio*corr,1.e-6))
            value = merit.max(0)
            s = int(np.argmax(value))
            score[kind] = value
            details[method+'/'+kind] = dict(source_ratios=ratios,reliability=reliability,
                                       from_signal=float(r[np.argmax(merit[:,s])]),boundaries=(loc[s]*n).round().astype(int).tolist())
        score['consensus'] = .5*(damage.stable(score['free'])+damage.stable(balanced))
        for k,v in score.items():
            out[method+'/'+k] = damage.stable(v)
    return out,details
