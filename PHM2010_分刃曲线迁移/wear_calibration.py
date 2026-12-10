"""Independent physical measurement-transfer models for the anonymous target trajectory."""
from itertools import permutations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge

from curve_evidence import geometry, health, location, projection, resample


def smooth(z, width=4):return gaussian_filter1d(z,width,axis=0,mode='nearest')


def trajectory(x,h):
    order=np.argsort(h,kind='stable')
    _,start,count=np.unique(h[order],return_index=True,return_counts=True)
    flat=x.reshape(len(x),-1)
    v=np.repeat(np.add.reduceat(flat[order],start,axis=0)/count[:,None],count,axis=0)
    return smooth(v).reshape(x.shape)


def endpoints(x):
    a=x[:10].mean(0); b=x[-10:].mean(0)
    span=np.maximum(np.quantile(x,.95,axis=0)-np.quantile(x,.05,axis=0),1e-6)
    delta=b-a
    sign=np.where(delta>=0,1.,-1.)
    z=np.clip((x-a)/(sign*np.maximum(abs(delta),.2*span)),-2,3)
    reliability=np.clip(abs(delta)/span,0,1)
    return z,reliability


def wear_normalized(w):
    lo,hi=w[:10].mean(0),w[-10:].mean(0)
    return (w-lo)/np.maximum(hi-lo,1e-6)


def poly(z):return np.stack((np.ones_like(z),z,z*(1.-z),z*(1.-z)*(2*z-1)),axis=-1)


def calibrate_channels(source,target,paired_wear):
    z=[endpoints(s) for s in source];tx,trel=endpoints(target)
    preds=[];risks=[];errors=[];coefficients=[]
    w=[wear_normalized(v[:,None]).ravel() for v in paired_wear]
    for (x,rel),y in zip(z,w):
        d=poly(x)
        gram=np.einsum('nfk,nfl->fkl',d,d)/len(x)
        rhs=np.einsum('nfk,n->fk',d,y)/len(x)
        gram+=np.diag([.0001,.0001,.035,.045])[None,:,:]
        c=np.linalg.solve(gram,rhs[...,None])[...,0];coefficients.append(c)
        fitted=np.einsum('nfk,fk->nf',d,c)
        # Penalize low agreement in curve shape in addition to absolute wear RMSE.
        q=geometry(len(y))[0]
        a=fitted-q@(q.T@fitted);b=y-q@(q.T@y)
        corr=(a.T@b)/np.maximum(1e-6,np.linalg.norm(a,axis=0)*np.linalg.norm(b))
        err=np.sqrt(((fitted-y[:,None])**2).mean(0))
        risks.append(err+.13*(1.-corr)+.10*(1.-rel));errors.append(err)
    risk=np.max(risks,axis=0)
    factor=np.exp(-np.clip((risk-risk.min())/.028,0,45))*trel**2+1e-12
    c=np.mean(coefficients,axis=0)
    inv=np.einsum('nfk,fk->nf',poly(tx),c)
    for a in (inv,tx):
        center=np.average(a,axis=1,weights=factor)
        for _ in range(3):
            wt=factor[None,:]/np.maximum(abs(a-center[:,None]),.035)
            center=(a*wt).sum(1)/wt.sum(1)
        preds.append(center)
    return preds


def arclength(source,target,paired_wear):
    # Calibrate wear increment per unit change of the measured force trajectory.
    # Absolute increments retain responses with opposite force-axis signs.
    def design(s):
        lo,hi=np.quantile(s,[.10,.90],axis=0)
        a=(s-lo)/np.maximum(hi-lo,1e-4)
        d=smooth(np.gradient(smooth(a,4),axis=0),4)*len(a)
        return np.column_stack((d,np.abs(d),d*np.clip(a,-1,2)))
    xs=[design(s) for s in source];xt=design(target)
    ys=[smooth(np.gradient(wear_normalized(w[:,None])[:,0]),4)*len(w) for w in paired_wear]
    mdl=Ridge(alpha=2*len(xt),solver='cholesky').fit(np.vstack(xs),np.concatenate(ys))
    inc=mdl.predict(xt)
    lower,upper=np.quantile(np.concatenate(ys),[.01,.99]);inc=np.clip(inc,max(0.,lower),max(upper,1.))
    return np.cumsum(inc)/len(inc)


def blade_curve(train,test,labels):
    # Permutation-invariant auxiliary supervision. Each tool contributes three measured
    # wear traces and three load-ranked tooth responses; the mapping is fitted on donors.
    X=[endpoints(v)[0] for v in train]; T=endpoints(test)[0]
    labels=[np.sort(y,axis=1) for y in labels]
    # Preserve the relative amplitudes of changes across the measured edges.
    norm=[(v-v[:10].mean(0))/max((v[-10:].mean(0)-v[:10].mean(0)).mean(),1.) for v in labels]
    matches=[]
    for x,w in zip(X,norm):
        q=geometry(len(x))[0]
        # Subtract mean-flute behavior to identify the permutation from differential response.
        delta=x-x.mean(1,keepdims=True);u=w-w.mean(1,keepdims=True)
        u=u-q@(q.T@u)
        best=None
        for perm in permutations(range(3)):
            y=u[:,perm].ravel();z=delta.reshape(-1,delta.shape[-1]);idx=np.arange(len(y)).reshape(-1,3)
            # Alternating blocks of donor measurements prevent a per-flute in-sample match.
            scores=[]
            for mask in ((np.arange(len(u))//20)%2==0,(np.arange(len(u))//20)%2==1):
                a,b=idx[mask].ravel(),idx[~mask].ravel()
                model=Ridge(alpha=len(a)*.15,solver='cholesky').fit(z[a],y[a]);scores.append(np.mean((model.predict(z[b])-y[b])**2))
            err=float(np.mean(scores))
            if best is None or err<best[0]:best=err,perm
        matches.append(w[:,best[1]])
    def design(x):
        mean=np.broadcast_to(x.mean(1,keepdims=True),x.shape)
        return np.concatenate((x,mean,.3*x*(1-x)),axis=2).reshape(len(x)*3,-1)
    a=np.vstack([design(x) for x in X]); y=np.concatenate([w.ravel() for w in matches]);xt=design(T)
    model=Ridge(alpha=.3*len(a),solver='cholesky').fit(a,y)
    return model.predict(xt).reshape(-1,3).mean(1)


def synthetic_times(n):
    u=np.linspace(0.,1.,n)
    for l,r in ((0.,1.),(0.,.9),(.08,1.),(.06,.94)):
        for early in (.6,1.,1.65):
            for late in (.65,1.,1.55):
                speed=1.+(early-1.)*(1.-u)**2+(late-1.)*u**2
                v=np.r_[0.,np.cumsum((speed[1:]+speed[:-1])/2)];v/=v[-1]
                yield (l+(r-l)*v)*(n-1)


def metacurve(source,target,wear):
    def profile(z):
        z,_=endpoints(z);pts=np.linspace(0,len(z)-1,14).astype(int)
        return (z[pts]-np.linspace(0,1,len(pts))[:,None]).ravel()
    x=[];y=[]
    for s,g in zip(source,wear):
        for coord in synthetic_times(len(s)):
            z=resample(s,coord);v=resample(g[:,None],coord)
            x.append(profile(z));y.append(location(projection(v).ravel()))
    x=np.stack(x);y=np.stack(y);sc=np.maximum(np.sqrt((x**2).mean(0)),.1)
    x=x/sc;xt=profile(target)/sc
    model=Ridge(alpha=.7*x.shape[1],solver='cholesky').fit(x,y)
    result=model.predict(xt[None,:])[0];lo=np.clip(result[0],40/315,1-80/315)
    return np.array([lo,np.clip(result[1],lo+40/315,1-40/315)])


def estimate(sources,target,times,wear,flutes):
    h=health(sources,target,times)
    paired=[trajectory(w[:,None],p).ravel() for w,p in zip(wear,h)]
    w_flute=[trajectory(w,p) for w,p in zip(flutes,h)]
    out={}
    for family in ('orders','tooth','geometry'):
        seq=[trajectory(s[family],p) for s,p in zip([*sources,target],h)]
        src,tx=seq[:-1],seq[-1]
        curves=calibrate_channels(src,tx,paired)
        curves.append(arclength(src,tx,paired))
        for key,v in zip(('calibrated','linear','rate'),curves):out[(family,key)]=location(projection(v[:,None]).ravel())
        out[(family,'warped')]=metacurve(src,tx,wear)
    g=[trajectory(s['edge'],p) for s,p in zip([*sources,target],h)]
    b=blade_curve(g[:-1],g[-1],w_flute)
    out[('geometry','flutes')]=location(projection(b[:,None]).ravel())
    out[('ensemble','consensus')]=np.median(np.stack(list(out.values())),axis=0)
    return h,out
