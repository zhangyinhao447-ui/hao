"""Estimate boundary-specific relative wear from anonymously ordered sensor responses."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.special import expit
from sklearn.isotonic import isotonic_regression


def observable(x, h):
    order=np.argsort(h,kind='stable');x=x[order].astype(float)
    x=gaussian_filter1d(median_filter(x,size=(5,1),mode='nearest'),3,axis=0,mode='nearest')
    start=x[:8].mean(0);scale=x[-8:].mean(0)-start;spread=np.quantile(x,.90,axis=0)-np.quantile(x,.10,axis=0)
    weight=np.clip(abs(scale)/np.maximum(spread,1e-5),0,1);direction=np.where(scale<0,-1.,1.)
    z=(x-start)*direction/np.maximum.reduce((abs(scale),.25*spread,np.full(len(scale),1e-6)))
    return np.clip(z,-1.,2.),weight,order


def fit_response(x,y):
    # Each channel is anchored at 0 and 1. Only the intermediate curvature
    # needs optical supervision, all of which comes from the labelled source.
    d=np.stack((x*(1.-x),x*(1.-x)*(2*x-1.)),axis=2)
    g=np.einsum('nfi,nfj->fij',d,d)/len(y);b=np.einsum('nfi,nf->fi',d,y[:,None]-x)/len(y)
    return np.linalg.solve(g+np.eye(2)*.015,b[:,:,None])[:,:,0]


def transform(z,coef):
    return z+z*(1.-z)*(coef[:,0]+coef[:,1]*(2*z-1.))


def calibrate(sources, destination, ht):
    fits=[];valid=[];cuts=[];support=[];widths=[];slopes=[]
    for xs,h,w,labels in sources:
        x,ws,order=observable(xs,h);y=(w-w.min())/max(w.max()-w.min(),1.);fractions=[y[labels>=j].min() for j in (1,2)];y=y[order]
        # Predict interleaved blocks without using the same source cut to fit
        # and assess its response. Keep the optical threshold in physical wear coordinates.
        predicted=np.empty_like(x)
        for block in (0,1):
            mask=(np.arange(len(y))//12)%2==block;predicted[mask]=transform(x[mask],fit_response(x[~mask],y[~mask]))
        err=[];levels=[];sd=[];signs=[]
        for q in fractions:
            local=.2+np.exp(-.5*((y-q)/.065)**2);err.append(np.sqrt(np.average((predicted-y[:,None])**2,weights=local,axis=0)))
            near=np.argsort(abs(y-q),kind='stable')[:24];levels.append(np.median(x[near],axis=0));sd.append(np.std(x[near],axis=0))
            low=x[(y>=q-.09)&(y<q)];high=x[(y>=q)&(y<=q+.09)];signs.append(np.sign(np.median(high,axis=0)-np.median(low,axis=0)))
        fits.append(fit_response(x,y));valid.append(np.stack(err)+.12*(1.-ws));cuts.append(fractions);support.append(levels);widths.append(sd);slopes.append(signs)
    z,rt,order=observable(destination,ht);combined=np.mean(fits,axis=0);target=transform(z,combined);result={'fraction':[],'local':[]}
    for j in (0,1):
        thresholds=np.array(cuts)[:,j];q=np.mean(thresholds);risk=np.max(np.stack(valid)[:,j],axis=0)
        level=np.mean(np.stack(support)[:,j],axis=0);variance=np.std(np.stack(support)[:,j],axis=0);sign=np.mean(np.stack(slopes)[:,j],axis=0)
        weights=np.exp(-np.clip((risk-risk.min())/.035,0.,30))*rt**2;weights/=max(weights.sum(),1e-8)
        odds=expit((target-q)/np.maximum(.03,risk));p=odds@weights
        noise=.035+np.mean(np.stack(widths)[:,j],axis=0)+variance;local_weight=weights*abs(sign)*np.exp(-np.minimum(variance,1.)/.12)
        p_local=(expit((z-level)*np.sign(sign)/noise)@local_weight)/max(np.sum(local_weight),1e-8)
        for name,v in [('fraction',p),('local',p_local)]:
            # A transition position is inferred from the unlabelled signal order;
            # no target-file index or empirically observed phase length is supplied.
            v=isotonic_regression(v,increasing=True);prob=np.interp(.5,np.r_[0.,v,1.],np.arange(len(v)+2)-.5)
            result[name].append(float(np.clip(prob,0,len(v))))
    result={k:np.asarray(v) for k,v in result.items()};result['both']=(result['local']+result['fraction'])/2.
    return result
