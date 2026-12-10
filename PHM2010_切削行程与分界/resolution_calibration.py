"""Select each transition on observed source histories at the resolution of the optical rule."""
import numpy as np
from scipy.interpolate import PchipInterpolator

import history_calibration as hist
from incumbent import ce,decode


MIX = (.25,.50,.75,1.)


def proposals(x,table,ids,ref):
    n = len(ids)
    ranges = hist.schedules(n)
    ys, donors = [],[]
    for _,g in table.groupby('tool',sort=True):
        g = g.sort_values('run',kind='stable')
        donors.append(hist.describe(x[g.signal_row.to_numpy()],ranges))
        ys.append(hist.labels(g.wear.to_numpy()))
    t = hist.describe(x[ids][np.argsort(ref['ht'],kind='stable')],ranges)
    grid = ce.geometry(n)[-1]
    out = {}
    for group in ('shape','amplitude'):
        pred = hist.regress([d[group] for d in donors],t[group],ys)
        for config,flat in pred.items():
            p = flat.reshape(len(ranges),-1)
            out[f'{group}/{config}/stage'] = np.clip(p[:,:2],0.,1.)
            curves = PchipInterpolator(np.linspace(0,1,21),p[:,2:].T)(np.linspace(0,1,n))
            index = np.argmax(ce.projection(curves),axis=0)
            out[f'{group}/{config}/curve'] = grid[index]
    return out


def rank_decision(h, fraction):
    v = np.sort(h)
    i = np.clip(int(np.rint(fraction*len(h))),1,len(h)-1)
    return h<(v[i-1]+v[i])*.5


def risk_table(p,ref,valid,data):
    n = len(p)
    h = ref['ht']
    stages = valid.stage_code.to_numpy()
    truth = stages[:,None]<np.array([1,2])[None,:]
    cutoffs = np.mean(p[:,None]<np.array([1,2])[None,:],axis=0)
    ranges = hist.schedules(n)/(n-1)
    begin,span = ranges[:,[0]],ranges[:,[-1]]-ranges[:,[0]]
    prior = np.clip((cutoffs[None,:]-begin)/span,0.,1.)
    wear = valid.wear.to_numpy()[np.argsort(h,kind='stable')]
    labels = hist.labels(wear)[:,:2]
    # Optical fit has a minimum number of samples in every stage. Sub-histories
    # that crop a transition contribute less evidence about its original location.
    available = .1+np.clip((np.minimum(prior,1.-prior)-.10)/.10,0.,1.)
    available[0] = 0.
    def score(cand, alpha):
        z = (1.-alpha)*prior+alpha*cand
        c = (1.-alpha)*cutoffs+alpha*cand[0]
        full = [np.mean(((p<j+1) if not alpha else rank_decision(h,c[j]))!=truth[:,j]) for j in range(2)]
        sub = np.sum(available*abs(z-labels),axis=0)/available.sum(0)
        return np.stack((full,sub))
    result = {('base',0.):score(prior,0.)}
    for k,x in data.items():
        for w in MIX:
            result[k,w] = score(x,w)
    return result


def learn(records,view_names,grid_width):
    keys = [('base',0.)]+[k for k in records[0] if k[0]!='base' and k[0].split('|')[0] in view_names]
    # Shape: two actual validation cutters x candidates x full/cropped history x boundaries.
    errors = np.stack([[r[k] for k in keys] for r in records])
    weights,report = {},{}
    for name,tolerance,crop_fraction in [('strict',0.,.5),('resolution',grid_width,.5),
                                         ('full_resolution',grid_width,.2),('risk_average',grid_width,.5)]:
        risks = errors[:,:,0,:]*(1.-crop_fraction)+errors[:,:,1,:]*crop_fraction
        robust = .5*(risks.mean(0)+risks.max(0))
        selected = np.zeros_like(robust)
        for j in (0,1):
            admissible = np.max(errors[:,:,0,j]-errors[:,[0],0,j],axis=0)<=tolerance+1.e-12
            pos = np.flatnonzero(admissible)
            if name=='risk_average':
                low = robust[pos,j].min()
                mass = np.exp(-np.minimum((robust[pos,j]-low)/max(grid_width,1.e-6),40.))
                # Equal prior mass per observation group prevents large feature
                # banks from automatically overwhelming the original classifier.
                counts = {}
                for idx in pos:
                    g = keys[idx][0].split('|')[0]
                    counts[g] = counts.get(g,0)+1
                mass /= np.array([counts[keys[idx][0].split('|')[0]] for idx in pos])
                selected[pos,j] = mass/mass.sum()
            else:
                selected[pos[np.argmin(robust[pos,j])],j] = 1.
        weights[name] = (keys,selected)
        report[name] = [[dict(readout=keys[i][0],mix=keys[i][1],weight=float(selected[i,j]),
                              validation=errors[:,i,:,j].tolist()) for i in np.flatnonzero(selected[:,j]>0)] for j in (0,1)]
    return weights,report


def classify(f,p,base,data,rule):
    keys,weights = rule
    if np.all(weights[0]==1.):
        return p
    prior = np.mean(p[:,None]<np.array([1,2])[None,:],axis=0)
    proposals = np.stack([prior if k=='base' else (1.-mix)*prior+mix*data[k][0] for k,mix in keys])
    ends = np.sum(proposals*weights,axis=0)*len(p)
    # Source optical labels have a four-cut grid. The small classifier preference
    # resolves exact ties between neighbouring admissible pairs.
    distance = np.sum((f.knots-ends[None,:])**2,axis=1)
    b = (base-base.min())/max(np.ptp(base),1.e-8)
    return decode(f.ref['ht'],f.knots,-distance+1.e-7*b)[0]
