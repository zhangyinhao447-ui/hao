"""Stage evidence from the spectral component left after conditioning on gross loading."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge


def robust(x):
    lo,mid,hi=np.quantile(x,[.1,.5,.9],axis=0)
    return np.clip((x-mid)/np.maximum(hi-lo,1e-4),-5,5)


def raw_views(orders,means,extra):
    rows=np.r_[0,1:25,49:65];z=orders[:,(slice(3,7) if extra else slice(0,3)),:,:][:,:,rows,:]
    vol=np.std(z[:,:,:,:7],axis=3);whole=z[:,:,:,-1];ab=np.column_stack((whole.reshape(len(z),-1),vol.reshape(len(z),-1)))
    base=orders[:,:3,[0,1,3,6],-1];load=np.column_stack((means,base.reshape(len(z),-1)))
    return load,ab


def residual_features(load,secondary,h):
    # Cross-fit the conditional response in disjoint regions of observable
    # health order. Every target quantity comes from simultaneous measurements.
    order=np.argsort(h,kind='stable');x=robust(load[order]);y=robust(secondary[order]);n=len(h)
    design=np.column_stack((x,np.tanh(2*x),x*np.tanh(x)));result=np.empty_like(y)
    for k in (0,1,2):
        valid=(np.arange(n)//12)%3==k
        model=Ridge(alpha=.14*np.sum(~valid),solver='cholesky').fit(design[~valid],y[~valid]);result[valid]=y[valid]-model.predict(design[valid])
    sm=gaussian_filter1d(result,5,axis=0,mode='nearest');stationary=gaussian_filter1d(abs(result-sm),7,axis=0,mode='nearest')
    shift=np.gradient(gaussian_filter1d(sm,8,axis=0,mode='nearest'),axis=0)*20
    return np.column_stack((sm,stationary,shift))[np.argsort(order)]


def evidence(source,target,groups,y,ht,knots):
    evidence={'tree':[],'linear':[]};sort=np.argsort(ht,kind='stable')
    for j in (1,2):
        cls=(y>=j).astype(int);weights=np.zeros(len(y));contrasts=[]
        for idx in groups:
            pos=idx[cls[idx]==1];neg=idx[cls[idx]==0];weights[pos]=len(idx)/(2*len(pos));weights[neg]=len(idx)/(2*len(neg))
            spread=np.quantile(source[idx],.85,axis=0)-np.quantile(source[idx],.15,axis=0)
            contrasts.append((np.median(source[pos],axis=0)-np.median(source[neg],axis=0))/np.maximum(spread,.04))
        c=np.stack(contrasts);reliability=np.min(c*np.sign(c.mean(0)),axis=0);selected=np.argsort(reliability,kind='stable')[-min(32,source.shape[1]):]
        a=source[:,selected];b=target[:,selected];models={
            'tree':HistGradientBoostingClassifier(learning_rate=.065,max_iter=75,max_leaf_nodes=5,min_samples_leaf=16,l2_regularization=6.,early_stopping=False,random_state=236),
            'linear':LogisticRegression(C=.3,max_iter=300,random_state=236)}
        for name,model in models.items():
            model.fit(a,cls,sample_weight=weights);p=model.predict_proba(b)[:,1];ratio=logit(np.clip(p,.02,.98));prefix=-np.r_[0.,np.cumsum(ratio[sort])];v=prefix[knots[:,j-1]]
            lo,mid,hi=np.quantile(v,[.1,.5,.9]);evidence[name].append((v-mid)/max(hi-lo,1.))
    scores={k:np.mean(v,axis=0) for k,v in evidence.items()};scores['both']=(scores['tree']+scores['linear'])/2.;return scores
