"""Calibrate a continuous wear sensor in micrometres, retaining between-cutter force levels."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge

import curve_evidence as ce
from ordinal import ranks
from wear_calibration import trajectory


def transform(x,base):
    mid=np.median(base,axis=0);lo,hi=np.quantile(base,[.1,.9],axis=0)
    span=np.maximum(hi-lo,np.maximum(np.abs(mid)*.015,1e-6))
    # The same sensor origin, scale and nonlinear expansion are used for every tool.
    return np.clip((x-mid)/span,-5,5)


def calibrate_level(xs,xt,wear,flutes):
    data=np.vstack(xs);z=[transform(x,data) for x in xs];target=transform(xt,data)
    x=np.vstack(z);vb=np.vstack([np.column_stack((w,np.sort(f,axis=1))) for w,f in zip(wear,flutes)])
    width=len(x);Y=vb/100.;out={}
    def expand(z):return np.column_stack((z,np.arcsinh(2*z),z*np.tanh(z)))
    a,b=expand(x),expand(target)
    curves=[]
    for power in (.5,1.,2.):
        mdl=Ridge(alpha=.12*width,solver='cholesky').fit(a,Y**power)
        pred=np.clip(mdl.predict(b),.015,12.)**(1./power)
        curves.append(.5*(pred[:,0]+pred[:,1:].mean(1)))
    out['level']=np.median(curves,axis=0)
    # Within-donor differences decouple the sensor-to-wear slope from cutter-specific intercepts.
    A=[];B=[]
    for raw,w in zip(z,wear):
        curve=expand(raw);W=w/100.
        A.append(.4*(curve-curve.mean(0)));B.append(.4*(W-W.mean()))
        for lag in (6,18,45):
            da=curve[lag:]-curve[:-lag];db=W[lag:]-W[:-lag]
            A.append(da);B.append(db)
    model=Ridge(alpha=.10*width,solver='cholesky',fit_intercept=False).fit(np.vstack(A),np.concatenate(B))
    out['differential']=model.predict(b)
    # Local nonlinearity, with an explicit linear extrapolation instead of a constant RBF tail.
    linear=Ridge(alpha=.15*width,solver='cholesky').fit(x,Y[:,0]);res=Y[:,0]-linear.predict(x)
    krr=KernelRidge(alpha=2.,kernel='rbf',gamma=1./x.shape[1]).fit(x,res)
    out['kernel']=linear.predict(target)+krr.predict(target)
    return out


def rate_model(xs,xt,source_h,ht,wear):
    base=np.vstack(xs)
    z=[transform(x,base) for x in xs];zt=transform(xt,base)
    # Associate source rates with the actual measured record using native source exposure.
    ys=[gaussian_filter1d(np.gradient(gaussian_filter1d(v,4,mode='nearest')),3,mode='nearest')*len(v)/100. for v in wear]
    def velocity(x,h):
        seq=trajectory(x,h);v=gaussian_filter1d(np.gradient(seq,axis=0),3,axis=0,mode='nearest')*len(seq)
        order=np.argsort(h,kind='stable');vv=np.empty_like(v);vv[order]=v
        return np.column_stack((x,.6*np.tanh(x*2),.12*vv,.12*abs(vv)))
    a=np.vstack([velocity(i,j) for i,j in zip(z,source_h)]);b=velocity(zt,ht)
    # Positive rate and constant of integration: only the shape changes the two-knot fit.
    y=np.maximum(np.concatenate(ys),.005);model=Ridge(alpha=.8*len(y),solver='cholesky').fit(a,np.log(y))
    lograte=np.clip(model.predict(b),np.log(y).min(),np.log(y).max());order=np.argsort(ht,kind='stable')
    seq=np.cumsum(np.exp(lograte[order]));out=np.empty_like(seq);out[order]=seq
    return out


def register(xs,xt,source_h,ht,wear):
    # Jointly infer a monotone correspondence and *transport the whole continuous VB
    # curve*. Target stages are re-estimated from that curve after registration.
    n=64;grid=(np.arange(n)+.5)/n;index=np.linspace(0,len(ht)-1,n).astype(int)
    sequences=[trajectory(x,h)[index] for x,h in zip([*xs,xt],[*source_h,ht])]
    base=np.vstack(xs);target=transform(sequences[-1],base);curves=[];loss=[]
    for q,h,w in zip(sequences[:-1],source_h,wear):
        source=transform(q,base)
        def norm(a):return (a-a.mean(0))/np.maximum(a.std(0),.10)
        zn,tn=norm(source),norm(target)
        # Combine relative shape with absolute changes. Per-channel losses cap the influence of runout offsets.
        rel=np.mean(np.minimum((zn[:,None]-tn[None,:])**2,2.),axis=2)
        ab=np.mean(np.minimum((source[:,None]-target[None,:])**2,1.),axis=2)
        local=rel+.35*ab
        acc=np.full((n+1,n+1),np.inf);acc[0,0]=0.;steps=np.zeros((n,n),dtype=int)
        for i in range(n):
            for j in range(n):
                prev=(acc[i,j],acc[i,j+1]+.025,acc[i+1,j]+.025);k=np.argmin(prev)
                acc[i+1,j+1]=local[i,j]+prev[k];steps[i,j]=k
        path=[];i=j=n-1
        while i>=0 and j>=0:
            path.append((i,j));k=steps[i,j];i-=int(k!=2);j-=int(k!=1)
        path=np.array(path);transport=np.array([np.median(path[path[:,1]==j,0]) for j in range(n)])
        donor=trajectory(w[:,None],h)[:,0]
        mapped=np.interp((transport+.5)/n,(np.arange(len(donor))+.5)/len(donor),donor)
        # Linear endpoint extrapolation avoids inserting two artificial flat segments.
        extended=np.r_[mapped[0]+(mapped[0]-mapped[1])/2,mapped,mapped[-1]+(mapped[-1]-mapped[-2])/2]
        curves.append(np.interp(ht,np.r_[0.,grid,1.],extended));loss.append(acc[-1,-1]/n)
    return np.average(curves,axis=0,weights=1/np.maximum(loss,.02))


def estimate(sources,target,times,wear,flutes):
    # Use the original order-only reference here. Enrich the continuous measurement model
    # independently, so noise in a new texture channel cannot rotate the ordering itself.
    observable=[ranks(s['orders'])-.5 for s in sources];corr=[]
    for v,w in zip(observable,wear):
        r=ranks(w)-.5;corr.append((r@v)/np.maximum(np.linalg.norm(r)*np.linalg.norm(v,axis=0),1e-8))
    corr=np.stack(corr);sign=np.sign(corr.mean(0));wt=np.maximum(np.min(corr*sign,axis=0),0.)**4
    coef=sign*wt/max(wt.sum(),1e-9);hs=[ranks(v@coef) for v in observable]
    ht=ranks((ranks(target['orders'])-.5)@coef);out={}
    for f in ('orders','loads','noise'):
        xs=[s[f] for s in sources];xt=target[f]
        values=calibrate_level(xs,xt,wear,flutes)
        values['rate']=rate_model(xs,xt,hs,ht,wear)
        values['registration']=register(xs,xt,hs,ht,wear)
        for key,v in values.items():
            seq=trajectory(v[:,None],ht)[:,0]
            out[(f,key)]=ce.location(ce.projection(seq[:,None]).ravel())
    out[('ensemble','median')]=np.median(np.stack(list(out.values())),axis=0)
    return [*hs,ht],out
