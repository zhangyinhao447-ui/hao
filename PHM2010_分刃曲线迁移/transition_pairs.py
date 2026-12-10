"""Learn whether two measured cuts straddle a boundary, using source stages only."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logit
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel

LAGS=(8,20,36,60)


def measurements(x,h):
    order=np.argsort(h,kind='stable');x=x[order];lo,md,hi=np.quantile(x,[.1,.5,.9],axis=0)
    v=np.clip((x-md)/np.maximum(hi-lo,.15),-4.,4.);s=gaussian_filter1d(v,3,axis=0,mode='nearest')
    n=len(x);l=[];r=[];gaps=[];data=[]
    for gap in LAGS:
        i=np.arange(n-gap);j=i+gap;k=gap//2
        pre=s[i]-s[np.maximum(i-k,0)];post=s[np.minimum(j+k,n-1)]-s[j];delta=s[j]-s[i]
        data.append(np.column_stack((delta,abs(delta),post-pre,pre+post,.6*(s[j]+s[i])/2)))
        l.extend(i);r.extend(j);gaps.extend([gap]*len(i))
    return dict(data=np.vstack(data),left=np.array(l),right=np.array(r),group=np.array(gaps),order=order)


def pair_score(donors,target,boundary):
    features=[];ys=[];weights=[]
    for pairs,stages in donors:
        yy=stages[pairs['order']]<=boundary
        crossed=(yy[pairs['left']]!=yy[pairs['right']]).astype(int);wt=np.zeros(len(crossed))
        for lag in LAGS:
            for val in (0,1):
                mask=(pairs['group']==lag)&(crossed==val);assert mask.any();wt[mask]=len(crossed)/(2*len(LAGS)*mask.sum())
        ys.append(crossed);weights.append(wt);features.append(pairs['data'])
    X=np.vstack(features);y=np.concatenate(ys);w=np.concatenate(weights)
    mean=np.average(X,axis=0,weights=w);sd=np.sqrt(np.average((X-mean)**2,axis=0,weights=w))+.07
    zs=(X-mean)/sd;zt=np.clip((target['data']-mean)/sd,-6,6)
    # Choose dimensions where crossings differ from matched, non-crossing spans
    # across all available donors. Every donor and every real spacing has equal mass.
    sign=[];offset=0
    for pair,lab in donors:
        n=len(pair['data']);s=zs[offset:offset+n];ww=w[offset:offset+n];yy=y[offset:offset+n].astype(bool)
        sign.append(np.average(s[yy],axis=0,weights=ww[yy])-np.average(s[~yy],axis=0,weights=ww[~yy]));offset+=n
    contrast=np.stack(sign);quality=np.abs(contrast.mean(0))/(.35+contrast.std(0));use=np.argsort(quality,kind='stable')[-min(48,len(quality)):];xs=zs[:,use];xt=zt[:,use]
    centers=[]
    for yy,xx in zip(ys,np.split(xs,np.cumsum([len(a) for a in ys])[:-1])):
        for j in (0,1):
            which=np.flatnonzero(yy==j);centers.extend(xx[which[np.linspace(0,len(which)-1,24).astype(int)]])
    centers=np.asarray(centers)
    def design(z):return np.column_stack((z,2.5*rbf_kernel(z,centers,gamma=.65/len(use))))
    m=Ridge(alpha=.12*len(w),solver='cholesky').fit(design(xs),y,sample_weight=w)
    probability=np.clip(m.predict(design(xt)),.04,.96);e=logit(probability)
    return e


def evidence(source,target,ref,y):
    systems=[];sets=[]
    for group in ref['source_rows']:
        sets.append((measurements(source[group],ref['hs'][group]),y[group]))
    target=measurements(target,ref['ht']);n=len(ref['ht']);l,r=target['left'],target['right']
    for boundary in (0,1):
        prob=pair_score(sets,target,boundary);by_lag=[]
        for lag in LAGS:
            keep=target['group']==lag;left=l[keep]+1;right=r[keep]+1
            diff=np.zeros(n+2);mass=np.zeros(n+2)
            np.add.at(diff,left,prob[keep]);np.add.at(diff,right,-prob[keep]);np.add.at(mass,left,1);np.add.at(mass,right,-1)
            local=diff.cumsum()[:n+1]/np.maximum(mass.cumsum()[:n+1],1.);by_lag.append(local)
        systems.append(np.mean(by_lag,axis=0))
    return np.stack(systems,axis=1)


def choose(ref,margin,pred,signal,strength):
    h=ref['ht'];n=len(h);order=np.argsort(h,kind='stable');cuts=np.flatnonzero(np.diff(h[order])>0)+1
    z=margin-margin.mean(1,keepdims=True);z=z/max(np.sqrt(np.mean(z*z)),.10)+.65*(np.eye(3)[pred]-1/3)
    prefix=np.vstack((np.zeros(3),z[order].cumsum(0)));point=np.column_stack((prefix[:,0]-prefix[:,1],prefix[:,1]-prefix[:,2]))
    def norm(q):
        lo,md,hi=np.quantile(q[40:n-39],[.1,.5,.9],axis=0);return (q-md)/np.maximum(hi-lo,.10)
    scores=norm(point)+strength*norm(signal);lo,hi=np.meshgrid(cuts,cuts,indexing='ij');valid=(lo>=40)&(hi-lo>=40)&(n-hi>=40);lo,hi=lo[valid],hi[valid]
    win=np.argmax(scores[lo,0]+scores[hi,1]);ix=np.array([lo[win],hi[win]]);b=(h[order[ix]]+h[order[ix-1]])/2
    return np.digitize(h,b),b
