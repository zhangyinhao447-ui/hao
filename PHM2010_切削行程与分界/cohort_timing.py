"""Calibrate sensor landmarks on reweighted collections of unchanged real source cuts."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from sklearn.isotonic import isotonic_regression


@lru_cache(maxsize=2)
def schedules(n):
    # The density profiles are drawn without seeing any phase labels. Nothing
    # here is passed to the SVM, Tucker fit, or the minority-stage generator.
    t=np.linspace(0.,1.,n);nodes=np.linspace(0.,1.,9);rng=np.random.default_rng(631987)
    bank=[np.ones(n)]
    for rep in range(128):
        scale=(.55,1.05,1.6)[rep%3];log_density=np.interp(t,nodes,rng.normal(size=len(nodes))*scale)
        w=np.exp(log_density-log_density.max());bank.append(w)
    s=np.stack(bank);s/=s.sum(1,keepdims=True);return s,np.column_stack((np.zeros(len(s)),np.cumsum(s,axis=1)))


def positions(data,h):
    order=np.argsort(h,kind='stable');z=gaussian_filter1d(median_filter(data[order],size=(7,1,1),mode='nearest'),4,axis=0,mode='nearest')
    n=len(z);levels=np.array([.10,.20,.33,.48,.62,.76,.88]);out=[]
    for view in (0,1):
        x=z[:,view];first=np.median(x[:10],axis=0);last=np.median(x[-10:],axis=0);xs=(x-first)*np.where(last>=first,1.,-1.)
        speed=abs(np.gradient(x,axis=0));speed[:5]=0.;speed[-5:]=0.;cum=np.cumsum(speed,axis=0);cum/=np.maximum(cum[-1],1e-8)
        crossing=[]
        for j in range(x.shape[1]):
            m=isotonic_regression(xs[:,j],increasing=True);a=np.mean(m[:8]);b=np.mean(m[-8:])
            if b-a < 1e-7:ix=np.rint((n-1)*levels).astype(int)
            else:ix=np.searchsorted(m,a+levels*(b-a))
            crossing.extend(ix.tolist());crossing.extend(np.searchsorted(cum[:,j],levels).tolist())
        out.append(np.clip(crossing,1,n-1))
    return np.stack(out),order


def calibrate(source,observed,labels,boundary):
    n=len(labels[0]);w,f=schedules(n);responses=[w@(y<boundary) for y in labels]
    # Each landmark induces the fraction of a source cohort observed before
    # it. A wrong landmark can be exposed by changing the empirical sampling density.
    matrices=[[f[:,loc] for loc in pos] for pos in source];risks=[]
    for a,y in zip(matrices,responses):
        r=(a[0]+a[1])*.5;risks.append(np.sqrt(np.mean((r-y[:,None])**2,axis=0))+.3*np.mean(abs(a[0]-a[1]),axis=0)+.4*abs(r[0]-y[0]))
    risk=np.max(risks,axis=0)
    if len(source)==2:
        total=(np.mean(matrices[0],axis=0)-np.mean(matrices[1],axis=0))-(responses[0]-responses[1])[:,None]
        risk+=.6*np.sqrt(np.mean(total*total,axis=0))
    selected=np.argsort(risk,kind='stable')[:min(56,len(risk))];r=risk[selected];prior=np.exp(np.clip(-(r-r.min())/.028,-20,0));prior/=prior.sum()
    X=[];Y=[]
    for a,y in zip(matrices,responses):
        for v in a:
            vv=v[:,selected];X.append(vv);Y.append(y);X.append(np.repeat(vv[:1],15,axis=0));Y.append(np.repeat(y[:1],15))
    if len(source)==2:
        X.append(2.*(np.mean(matrices[0],axis=0)[:,selected]-np.mean(matrices[1],axis=0)[:,selected]));Y.append(2.*(responses[0]-responses[1]))
    X=np.vstack(X);Y=np.concatenate(Y);tx=np.mean(observed[:,selected],axis=0)/n
    predicted={'stable':float(tx@prior)};G=X.T@X/len(X);remaining=X.T@(Y-X@prior)/len(Y)
    # Preserve unit total mass. A modest signed correction permits tool-specific
    # extrapolation while the positive prior favours independently repeatable landmarks.
    for name,penalty in [('shrink',.02),('contrast',.002)]:
        beta=prior+np.linalg.solve(G+np.ones_like(G)+np.eye(len(G))*penalty,remaining)
        predicted[name]=float(tx@beta)
    return predicted,dict(count=len(selected),mean_rank_error=float(np.average(r,weights=prior)),landmark_sd=float(np.sqrt(np.average((tx-tx@prior)**2,weights=prior))))


def estimate(x,table,ids,ref):
    source=[];labels=[];sr=table.signal_row.to_numpy();y=table.stage_code.to_numpy()
    for idx in ref['source_rows']:
        pos,order=positions(x[sr[idx]],ref['hs'][idx]);source.append(pos);labels.append(y[idx][order])
    target,_=positions(x[ids],ref['ht']);lower,info1=calibrate(source,target,labels,1);upper,info2=calibrate(source,target,labels,2)
    out={k:np.array([lower[k],upper[k]]) for k in lower};return out,[info1,info2]
