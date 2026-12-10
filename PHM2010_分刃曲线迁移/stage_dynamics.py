"""Identify ordered stages by local changes of anonymous force profiles instead of wear levels."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel


def features(x,h):
    """Local slopes, changes of slope and residual scatter, returned in input record order."""
    x=np.asarray(x,float);h=np.asarray(h,float);lo,mid,hi=np.quantile(x,[.10,.50,.90],axis=0)
    x=np.clip((x-mid)/np.maximum(hi-lo,np.maximum(.005*abs(mid),1e-6)),-5,5)
    sign=np.sign(np.median(x[h>.85],axis=0)-np.median(x[h<.15],axis=0));sign[sign==0]=1.
    x*=sign;delta=h[None,:]-h[:,None];out=[];slopes=[]
    for width in (.035,.085):
        z=delta/width;W=np.exp(-.5*z*z);W/=W.sum(1,keepdims=True)
        powers=[W,W*z,W*z*z,W*z**3,W*z**4];mom=np.stack([p.sum(1) for p in powers],axis=1)
        gram=mom[:,np.add.outer(np.arange(3),np.arange(3))]+np.diag([1e-7,.0001,.002])[None,:,:]
        Y=np.stack([p@x for p in powers[:3]],axis=1)
        coef=np.linalg.solve(gram,Y)
        rms=np.sqrt(np.maximum(W@(x*x)-2*(coef*Y).sum(1)+np.einsum('nif,nij,njf->nf',coef,gram,coef),1e-6))
        slope=coef[:,1]/width;curvature=coef[:,2]/(width**2)
        slopes.append(slope);out.extend((np.arcsinh(slope*.2),np.arcsinh(curvature*.012),np.log(rms+.025)))
    out.extend((np.arcsinh(.30*(slopes[0]-slopes[1])),np.arcsinh(.15*abs(slopes[0]))))
    result=np.column_stack(out)
    assert np.isfinite(result).all();return result


def evidence(src,target,stages,domains):
    # Each source domain and stage receives equal total weight. No state duration
    # is transferred. A new tool's two boundaries are estimated jointly downstream.
    ds=np.unique(domains);class_weights=np.zeros(len(stages));parts=[]
    for d in ds:
        idx=np.flatnonzero(domains==d)
        for c in range(3):
            j=idx[stages[idx]==c];class_weights[j]=len(stages)/(3*len(ds)*len(j))
        parts.append(np.stack([np.mean(src[idx[stages[idx]==c]],axis=0) for c in range(3)]))
    mid=np.average(src,axis=0,weights=class_weights);sd=np.sqrt(np.average((src-mid)**2,axis=0,weights=class_weights))
    sd=np.maximum(sd,.12);x=(src-mid)/sd;t=np.clip((target-mid)/sd,-6,6);p=np.stack(parts)/sd
    p-=p.mean(axis=1,keepdims=True)
    signal=np.mean(p.mean(0)**2,axis=0);heterogeneity=np.mean((p-p.mean(0))**2,axis=(0,1))
    keep=np.argsort(signal/(.12+heterogeneity),kind='stable')[-min(80,x.shape[1]):]
    x=x[:,keep];t=t[:,keep];y=np.eye(3)[stages]-1/3
    fit=Ridge(alpha=.32*len(src),solver='cholesky').fit(x,y,sample_weight=class_weights)
    lin=fit.predict(t);K=rbf_kernel(x,gamma=.5/x.shape[1]);Kt=rbf_kernel(t,x,gamma=.5/x.shape[1]);weights=np.linalg.solve(K+np.diag(2./class_weights),y)
    kernel=Kt@weights
    def normalized(q):
        q=q-q.mean(1,keepdims=True);return q/max(np.sqrt(np.mean(q*q)),.16)
    return .5*(normalized(lin)+normalized(kernel))


def decide(h,base,pred,dyn,strength):
    if strength==0:return pred.copy()
    z=base-base.mean(1,keepdims=True);z=z/max(np.sqrt(np.mean(z*z)),.10)
    obj=z+.6*(np.eye(3)[pred]-1/3)+strength*dyn
    ix=np.argsort(h,kind='stable');hs=h[ix];prefix=np.vstack((np.zeros(3),np.cumsum(obj[ix],axis=0)))
    # Allow distinct ranks to define either change point. The same minimum phase
    # length is specified by the original labeling protocol for all tools.
    gaps=np.flatnonzero(hs[1:]!=hs[:-1])+1
    left,right=np.meshgrid(gaps,gaps,indexing='ij');valid=(left>=40)&(right-left>=40)&(len(h)-right>=40)
    l,r=left[valid],right[valid];s=prefix[l,0]+prefix[r,1]-prefix[l,1]+prefix[-1,2]-prefix[r,2];j=int(np.argmax(s))
    th=(hs[[l[j]-1,r[j]-1]]+hs[[l[j],r[j]]])/2
    return np.digitize(h,th)
