"""Learn real cut-pair wear increments and fit their implied three-slope wear trajectory."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
import transition_pairs as tp


def read_increments(pairs,measured):
    # Normalize within each donor. An intercept in optical wear cancels in every pair.
    span=max(np.quantile(measured,.98)-np.quantile(measured,.02),1.)
    w=gaussian_filter1d(measured[pairs['order']]/span,3,mode='nearest');left,right=pairs['left'],pairs['right'];n=len(w)
    increment=w[right]-w[left];rate=increment*n/(right-left)
    return np.column_stack((rate,np.log(np.maximum(rate,.035))))


def predict_rate(source,target,measured):
    Y=[read_increments(p,w) for p,w in zip(source,measured)];design=[p['data'] for p in source];A=np.vstack(design);B=np.vstack(Y)
    lo,high=np.quantile(A,[.1,.9],axis=0);mid=np.median(A,axis=0);span=np.maximum(high-lo,.12);xs=np.clip((A-mid)/span,-5,5);xt=np.clip((target['data']-mid)/span,-5,5)
    offsets=np.cumsum([len(z) for z in Y]);splits=np.split(xs,offsets[:-1]);corr=[]
    for x,y in zip(splits,Y):
        xx=x-x.mean(0);yy=y-y.mean(0);corr.append((xx.T@yy)/np.maximum(np.sqrt((xx*xx).sum(0)[:,None]*(yy*yy).sum(0)),.0001))
    cc=np.stack(corr);confidence=np.mean(abs(cc.mean(0))/(.14+cc.std(0)),axis=1);sel=np.argsort(confidence,kind='stable')[-min(58,len(confidence)):];xs=xs[:,sel];xt=xt[:,sel]
    centers=np.vstack([x[np.linspace(0,len(x)-1,56).astype(int)][:,sel] for x in splits]);scale=.65/len(sel)
    def feat(x):return np.column_stack((x,2.5*rbf_kernel(x,centers,gamma=scale)))
    mdl=Ridge(alpha=.13*len(A),solver='cholesky').fit(feat(xs),B);est=mdl.predict(feat(xt));q=np.quantile(B,[.005,.995],axis=0);est=np.clip(est,q[0],q[1]);return {'linear':np.maximum(est[:,0],.015),'log':np.exp(est[:,1])}


@lru_cache(maxsize=1)
def geometry(n):
    u=np.arange(n)/(n-1);knots=np.arange(40,n-40+1,4);indices=np.array([(i,j) for i,j in combinations(range(len(knots)),2) if knots[j]-knots[i]>=40]);i,j=indices.T
    left=np.concatenate([np.arange(n-gap) for gap in tp.LAGS]);right=np.concatenate([np.arange(n-gap)+gap for gap in tp.LAGS]);du=u[right]-u[left]
    hinge=np.maximum(u[:,None]-u[knots],0.);design=np.column_stack((np.ones(len(left)),(hinge[right]-hinge[left])/du[:,None]));weight=np.ones(len(left))
    for gap in tp.LAGS:
        loc=(right-left)==gap;weight[loc]=1./(len(tp.LAGS)*loc.sum())
    cells=np.column_stack((np.zeros(len(i),int),i+1,j+1));gram=design.T@(design*weight[:,None]);inv=np.linalg.inv(gram[cells[:,:,None],cells[:,None,:]]+1e-7*np.eye(3)[None]);return knots[indices],design,cells,inv,weight


def surfaces(source,target,reference,wear):
    groups=reference['source_rows'];donors=[tp.measurements(source[j],reference['hs'][j]) for j in groups];test=tp.measurements(target,reference['ht']);n=len(target)
    rate=predict_rate(donors,test,[wear[j] for j in groups]);knots,X,cells,inv,weight=geometry(n);out={}
    for name,z in rate.items():
        rhs=X.T@(weight*z);c=np.einsum('nij,nj->ni',inv,rhs[cells]);res=np.sum(weight*z*z)-np.sum(c*rhs[cells],axis=1)
        # Mild penalty for wear decreasing or the central stage wearing faster
        # than both outer stages; the fitted continuous curve remains data-driven.
        s=np.cumsum(c,axis=1);penalty=.3*np.sum(np.minimum(s,0)**2,axis=1)+.12*(np.maximum(s[:,1]-s[:,0],0)**2+np.maximum(s[:,1]-s[:,2],0)**2)
        merit=-res-penalty;lo,mid,hi=np.quantile(merit,[.1,.5,.9]);out[name]=(merit-mid)/max(hi-lo,.002)
    out['both']=.5*(out['linear']+out['log']);return knots,out


def select(h,base,knots,curve,amount):
    # Evaluate the same optical two-knot grid jointly for both boundaries.
    i,j=knots.T;score=base[i,0]+base[j,1]+amount*curve;best=np.argmax(score);hs=np.sort(h);p=knots[best];b=(hs[p-1]+hs[p])/2
    return np.digitize(h,b),b
