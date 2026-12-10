"""Estimate a single target wear trajectory from source-calibrated sensor responses."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from wear_increments import geometry


def response_basis(w):
    knots = np.linspace(0., 1., 11)
    return np.column_stack((np.ones(len(w)), w, np.exp(-.5*((w[:,None]-knots)/.11)**2)))


def norm(z):
    lo, mid, hi = np.quantile(z, [.1,.5,.9], axis=0)
    return np.clip((z-mid)/np.maximum(hi-lo,.0001),-5.,5.)


def wear_template(table):
    run = table.run.to_numpy(); w = table.wear.to_numpy(); y=table.stage_code.to_numpy()
    pos=(run-run.min())/(run.max()-run.min()); bounds=np.array([pos[y>=j].min() for j in (1,2)])
    design=np.column_stack((np.ones(len(w)),pos,np.maximum(pos[:,None]-bounds,0.)))
    coef=np.linalg.lstsq(design,w,rcond=None)[0];rates=np.maximum(np.cumsum(coef[1:]),1e-3)
    lengths=np.diff(np.r_[0.,bounds,1.]);stages=lengths*rates;stages/=stages.sum()
    return rates/rates[1],stages


def calibration(donors, measurements):
    response=[];weights=[];grid=np.linspace(0.,1.,101)
    for group, x in zip(donors,measurements):
        wear=group.wear.to_numpy(); z=(wear-wear.min())/max(wear.max()-wear.min(),1e-4)
        design=response_basis(z);obs=norm(x.mean(axis=1));ridge=np.full(design.shape[1],1.);ridge[:2]=(.001,.05)
        coef=np.linalg.solve(design.T@design+np.diag(ridge),design.T@obs);fitted=design@coef
        predicted=response_basis(grid)@coef
        vr=np.mean((obs-obs.mean(0))**2,axis=0);reliability=1-np.mean((fitted-obs)**2,axis=0)/np.maximum(vr,1e-5)
        response.append(predicted);weights.append(np.clip(reliability,0.,1.))
    quality=np.min(weights,axis=0);all_curves=np.stack(response);consensus=all_curves.mean(0)
    if len(donors)>1:
        residual=np.mean((all_curves-consensus)**2,axis=(0,1));variance=consensus.var(0)
        quality*=variance/np.maximum(variance+residual,.0001)
    cols=np.argsort(quality,kind='stable')[-min(24,len(quality)):]
    weights=np.maximum(quality[cols],.01)**2;weights/=weights.sum()
    return consensus[:,cols],cols,weights


def project(data, count, remove_linear):
    # Offsets and positive sensor gains may vary with the cutter. Removing a
    # linear background focuses the comparison on changes in wear rate.
    s=data-data.mean(axis=-2,keepdims=True)
    if remove_linear:
        q=np.linspace(-1.,1.,count);q/=np.linalg.norm(q);s=s-np.sum(s*q[:,None],axis=-2,keepdims=True)*q[:,None]
    return s/np.maximum(np.linalg.norm(s,axis=-2,keepdims=True),1e-5)


def likelihood(table, src_views, tgt_view, ht):
    groups=[np.flatnonzero(table.tool.to_numpy()==k) for k in sorted(table.tool.unique())]
    donors=[table.iloc[j] for j in groups];library,cols,weights=calibration(donors,[src_views[j] for j in groups]);n=len(ht)
    knots=geometry(n)[0];bins=63;u=((np.arange(bins)+.5)/bins)[None,:];left,right=(knots/(n-1)).T
    left=left[:,None];right=right[:,None];interval=[np.minimum(u,left),np.clip(u-left,0.,right-left),np.maximum(u-right,0.)]
    frac=[s/d for s,d in zip(interval,(left,right-left,1.-right))];dest=tgt_view[np.argsort(ht,kind='stable')][:,:,cols]
    observed=dest.reshape(bins,n//bins,2,len(cols)).mean(1);observed=gaussian_filter1d(observed,1.,axis=0,mode='nearest')
    target={d:[project(observed[:,j],bins,d) for j in (0,1)] for d in (False,True)}
    merits={d:[] for d in target}
    for g in donors:
        rates,shares=wear_template(g);by_rate=sum(s*r for s,r in zip(interval,rates));total=left*rates[0]+(right-left)*rates[1]+(1.-right)*rates[2]
        by_share=sum(s*a for s,a in zip(frac,shares))
        for path in (by_rate/total,by_share):
            loc=np.clip(path*100,0,100);i=loc.astype(int);p=loc-i
            predicted=library[i]+p[:,:,None]*(library[np.minimum(i+1,100)]-library[i]);del loc
            for d in target:
                fit=project(predicted,bins,d);corr=np.mean([np.sum(fit*z,axis=1) for z in target[d]],axis=0)
                merits[d].append((corr*abs(corr))@weights)
    scores={}
    for name,d in [('level',False),('curvature',True)]:
        value=np.max(np.stack(merits[d]),axis=0);lo,mid,hi=np.quantile(value,[.1,.5,.9]);scores[name]=(value-mid)/max(hi-lo,.008)
    scores['both']=.5*(scores['curvature']+scores['level'])
    return scores
