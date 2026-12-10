"""Source supervised wear-curve shape and anonymous signal-trajectory registration."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from ordinal import ranks,center_scale,landmarks


def bin_curve(h,data):
    idx=np.argsort(h,kind="stable")
    return np.stack([np.median(data[i],axis=0) for i in np.array_split(idx,45)])


def elastic(a,b,src_bounds):
    # Smooth source/target sensor trajectories; register across signal rank with a monotone path.
    a,b=(gaussian_filter1d(z,1.2,axis=0,mode="nearest") for z in (a,b))
    cost=cdist(a,b,"sqeuclidean")/a.shape[1]
    slope=cdist(np.gradient(a,axis=0),np.gradient(b,axis=0),"sqeuclidean")/a.shape[1]
    cost+=2*slope
    n=len(a)
    ii,jj=np.indices((n,n))
    cost+=.12*((ii-jj)/n)**2
    acc=np.full((n+1,n+1),np.inf);acc[0,0]=0.
    prev=np.zeros((n,n),np.int8)
    for i in range(n):
        for j in range(max(0,i-15),min(n,i+16)):
            options=(acc[i,j],acc[i,j+1]+.008,acc[i+1,j]+.008)
            k=np.argmin(options)
            acc[i+1,j+1]=cost[i,j]+options[k]
            prev[i,j]=k
    path=[]
    i=j=n-1
    while i>=0 and j>=0:
        path.append((i,j))
        k=prev[i,j]
        if k!=2:i-=1
        if k!=1:j-=1
    path=np.array(path)
    curve=np.array([np.median(path[path[:,0]==i,1]) for i in range(n)])
    v=np.interp(src_bounds,(np.arange(n)+.5)/n,(curve+.5)/n)
    return v,acc[-1,-1]/n


def derived(sx,tx,src,ref):
    sources=ref["source_rows"]
    z=np.zeros_like(sx);q=np.zeros_like(sx)
    exposure=np.zeros(len(src))
    for idx in sources:
        z[idx]=center_scale(sx[idx])
        q[idx]=ranks(sx[idx])-.5
        exposure[idx]=ranks(src.run.to_numpy()[idx])-.5
    zt=center_scale(tx)
    age=Ridge(alpha=8.,solver="svd").fit(q,exposure)
    hs=np.zeros(len(src))
    for idx in sources:
        hs[idx]=ranks(.5*ref["hs"][idx]+.5*ranks(age.predict(q[idx])))
    ht=ranks(.5*ref["ht"]+.5*ranks(age.predict(ranks(tx)-.5)))
    sub={**ref,"hs":hs,"ht":ht}
    own=ref["src"]
    bx=[bin_curve(hs[i],z[i]) for i in sources]
    bt=bin_curve(ht,zt)
    curves=[];costs=[]
    for a,k in zip(bx,own):
        mapped,cost=elastic(a,bt,k)
        curves.append(mapped);costs.append(cost)
    warp=np.average(curves,axis=0,weights=1/np.maximum(costs,.005))

    # Fit level, slope, and curvature of the normalized source wear curve. At
    # inference the abscissa is inferred from signal only; target cuts are unavailable.
    wear=[]
    for i in sources:
        w=src.wear.to_numpy()[i]
        lo,hi=np.quantile(w,[.01,.99])
        wear.append(gaussian_filter1d(bin_curve(hs[i],(w-lo)/max(hi-lo,1.)),1.1,mode="nearest"))
    outputs=[]
    ns=(sx.shape[1]-6)//24
    groups=[np.arange(sx.shape[1]),np.r_[np.arange(6),6+np.arange(12*ns)],
            np.r_[np.arange(6),6+12*ns+np.arange(12*ns)],
            np.r_[np.arange(6),6+np.arange(12*ns).reshape(ns,12)[:,[0,1,2,3,4]].ravel()]]
    for g in groups:
        def design(values):
            a=values[:,g]
            return np.column_stack((a,.5*np.square(np.clip(a,-2.,2.)),np.tanh(2*a)))
        mats=[]; targets=[]
        for raw,w in zip(bx,wear):
            a=design(gaussian_filter1d(raw,1.1,axis=0,mode="nearest"))
            aug=np.column_stack((np.ones(len(a)),a))
            # Derivatives across several bins suppress single-cut noise.
            mats.extend([aug,3*(aug[4:]-aug[:-4]),8*(aug[8:]-2*aug[4:-4]+aug[:-8])])
            targets.extend([w,3*(w[4:]-w[:-4]),8*(w[8:]-2*w[4:-4]+w[:-8])])
        model=Ridge(alpha=3.,fit_intercept=False,solver="svd").fit(np.vstack(mats),np.concatenate(targets))
        def infer(raw):
            a=design(gaussian_filter1d(raw,1.1,axis=0,mode="nearest"))
            curve=model.predict(np.column_stack((np.ones(len(a)),a)))
            seq=np.interp((np.arange(len(tx))+.5)/len(tx),(np.arange(len(a))+.5)/len(a),curve)
            return landmarks(np.arange(len(seq)),seq[:,None])[0]
        bias=np.mean([k-infer(a) for k,a in zip(own,bx)],axis=0)
        outputs.append(infer(bt)+bias)
    curve=np.median(outputs,axis=0)
    def safe(v):
        lo=np.clip(v[0],.065,.65)
        return np.array([lo,np.clip(v[1],lo+.12,.935)])
    sub.update(elastic=safe(warp),curvature=safe(curve),combined=safe(.5*ref["proxy"]+.5*curve),
               shape_models=np.asarray(outputs).tolist())
    return sub
