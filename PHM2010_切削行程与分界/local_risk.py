"""Estimate transition-readout risk on measured donor histories similar to the anonymous query."""
import numpy as np

import history_calibration as hist
from incumbent import decode


def fingerprint(x,h,full=False):
    order=np.argsort(h,kind='stable')
    ranges=hist.schedules(len(h))
    d=hist.describe(x[order],ranges[:1] if full else ranges)
    return d['amplitude'],d['shape']


def distances(fingerprints,target):
    # Each signal view and each of amplitude/shape contribute equally; the
    # number of extracted features does not give a sensor extra voting weight.
    d=[]
    between=[]
    for i in range(len(target)):
        examples=np.vstack([z[i] for z in fingerprints])
        midpoint=np.median(examples,axis=0)
        scale=np.maximum(np.quantile(examples,.9,axis=0)-np.quantile(examples,.1,axis=0),
                         .002*np.maximum(np.abs(midpoint),1.e-4))
        a=(examples-midpoint)/scale
        t=(target[i]-midpoint)/scale
        d.append(np.mean(np.minimum((a-t)**2,9.),axis=1))
        between.append(float(np.mean(np.minimum((a[0]-a[len(fingerprints[0][i])])**2,9.))))
    dd=np.sqrt(np.mean(d,axis=0))
    cross=np.sqrt(np.mean(between))
    n=len(fingerprints[0][0])
    novelty=float(min(dd[0],dd[n])/max(cross,.10))
    return dd,novelty


def examples(p,f,source_validation,estimates):
    truth=source_validation.stage_code.to_numpy()
    wear=source_validation.wear.to_numpy()
    order=np.argsort(f.ref['ht'],kind='stable')
    labels=hist.labels(wear[order])[:,:2]
    labels[0]=np.mean(truth[:,None]<np.array([1,2])[None,:],axis=0)
    n=len(p)
    ranges=hist.schedules(n)/(n-1)
    q0=np.mean(p[:,None]<np.array([1,2])[None,:],axis=0)
    baseline=np.clip((q0-ranges[:,[0]])/(ranges[:,[-1]]-ranges[:,[0]]),0.,1.)
    return {'base':baseline-labels,**{k:v-labels for k,v in estimates.items()}}


def calibrate(errors,dist,novelty,bank,individual,prior,mode):
    keys=['base',*bank]
    signed=np.concatenate([np.stack([err[k] for k in keys],axis=1) for err in errors])
    n=len(signed)//2
    weights=np.ones(len(signed))
    weights[[0,n]]=12.
    bandwidth=max(np.quantile(dist,.32)-dist.min(),.075)
    locality=np.exp(-np.minimum((dist-dist.min())/bandwidth,7.))
    def normalize(x):
        return x/x.sum()
    support=novelty**2/(1.+novelty**2)
    mix={'local':.72,'agreement':.72,'conditional':.25+.65*support}[mode]
    w=(1.-mix)*normalize(weights)+mix*normalize(locality*weights)
    absolute=np.tensordot(w,abs(signed),axes=(0,0))
    raw=np.stack([prior]+[bank[k][0] for k in bank])
    per_source=[np.stack([prior]+[b[k][0] for k in bank]) for b in individual]
    disagree=abs(per_source[0]-per_source[1])
    # Baseline uncertainty is observable between the two source full-history
    # validation errors; it receives the same units as the auxiliary estimates.
    disagree[0]=abs(signed[0,0]-signed[n,0])
    penalty=0. if mode=='local' else (.35 if mode=='agreement' else .25*(1.-support))
    risk=absolute+penalty*disagree
    if mode=='conditional':
        # Apply only the component of signed source bias shared by both donors.
        bias=[]
        for block in np.array_split(np.arange(len(signed)),2):
            bias.append(np.tensordot(normalize(w[block]),signed[block],axes=(0,0)))
        common=np.maximum(np.minimum(abs(bias[0]),abs(bias[1])),0.)*np.sign(bias[0])*(bias[0]*bias[1]>0.)
        raw=raw-.5*np.clip(common,-.15,.15)
    mass=np.exp(-np.minimum((risk-risk.min(0))/.032,35.))
    groups=[k.split('|')[0] for k in keys]
    for g in set(groups):
        where=np.array(groups)==g
        mass[where]/=where.sum()
    mass/=mass.sum(0)
    value=np.sum(raw*mass,axis=0)
    return value,dict(novelty=novelty,base_mass=mass[0].tolist(),effective_histories=float(1./(w@w)),
                      top_readout=[keys[int(i)] for i in np.argmax(mass,axis=0)])


def predict(p,fold,score,fraction):
    v=np.sum((fold.knots-len(p)*fraction)**2,axis=1)
    scale=(score-score.min())/max(np.ptp(score),1.e-7)
    return decode(fold.ref['ht'],fold.knots,-v+1.e-7*scale)[0]
