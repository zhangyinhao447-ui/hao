"""Transfer the nonlinear part of each measured flute's wear history from its load history."""
from itertools import permutations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
import curve_evidence as ce


def track(raw,h):
    order=np.argsort(h,kind='stable');p=raw[order].mean(1)
    # A tooth is identified only up to permutation. Track relative pulse shape and load,
    # using neighbors in observable health order and never any test-cut identifier.
    level=p[:,:,:3];mag=np.linalg.norm(level,axis=2);avg=mag.mean(axis=2);peak=np.quantile(mag,.9,axis=2)
    q=np.stack((avg,peak,mag.std(-1),np.mean(abs(np.diff(mag,axis=-1)),axis=-1)),axis=2)
    unit=level/np.maximum(mag[:,:,None,:],1e-6);direction=unit.reshape(len(p),3,3,4,12).mean(-1).reshape(len(p),3,-1)
    phase=mag.reshape(len(p),3,6,8).mean(-1)/np.maximum(avg[:,:,None],1e-6)
    rel=q/np.maximum(q.mean(1,keepdims=True),1e-6)
    axis=np.sqrt((level**2).mean(-1));signal=np.concatenate((q,axis,rel,phase,direction),axis=2)
    idvec=np.concatenate((2*rel,phase,direction),axis=2)
    local=np.arange(3)[None,:].repeat(len(p),axis=0)
    # A smoothed local template avoids accumulating a hard nearest-neighbor switch.
    for _ in range(3):
        canon=np.take_along_axis(idvec,local[:,:,None],axis=1)
        sm=gaussian_filter1d(canon,8,axis=0,mode='nearest')
        for i in range(len(p)):
            cost=np.mean((sm[i,:,None,:]-idvec[i,None,:,:])**2,axis=-1)
            _,local[i]=linear_sum_assignment(cost)
    aligned=np.take_along_axis(signal,local[:,:,None],axis=1)
    return aligned,order


def descriptors(z):
    # Each row represents one of three load trajectories. Preserve absolute load and
    # cross-tooth imbalance, along with the shape of changes through tool life.
    bins=np.stack([np.median(z[i],axis=0) for i in np.array_split(np.arange(len(z)),9)])
    raw=bins[:,:,:7];relative=bins[:,:,7:11];texture=bins[:,:,11:]
    absolute=np.concatenate((np.log(np.maximum(raw,1e-6)),relative,texture),axis=2)
    def flatten(v):return v.transpose(1,0,2).reshape(3,-1)
    shape=(raw-raw[:1])/np.maximum(abs(raw[-1:]-raw[:1]),.3*np.maximum(np.mean(raw,axis=0,keepdims=True),1e-5))
    d0=flatten(np.concatenate((absolute[:2],absolute[4:5],absolute[-2:]),axis=0))
    d1=flatten(np.concatenate((shape,relative,texture),axis=2))
    imbalance=raw/np.maximum(raw.mean(1,keepdims=True),1e-5)
    d2=flatten(np.concatenate((np.log(np.maximum(raw[:,:,:2],1e-5)),imbalance,relative),axis=2))
    return dict(level=d0,shape=d1,loadshare=d2)


def match(z,perm_wear):
    # Compare all six possible correspondences against real paired donor measurements.
    # Within-cutter differential changes supply the mapping, the target has no wear table.
    zz=gaussian_filter1d(z,4,axis=0,mode='nearest');zz=zz-zz[:8].mean(0);zz=zz-zz.mean(1,keepdims=True)
    x=zz.reshape(len(z)*3,-1);x/=np.maximum(x.std(0),.03)
    w=perm_wear-perm_wear[:8].mean(0);w-=w.mean(1,keepdims=True);w/=max(w.std(),1.)
    indices=np.arange(len(x)).reshape(-1,3);scores=[];perms=list(permutations(range(3)))
    for per in perms:
        target=w[:,per].ravel();err=[]
        for k in range(3):
            mask=(np.arange(len(z))//25)%3==k;a=indices[~mask].ravel();b=indices[mask].ravel()
            mdl=Ridge(alpha=.3*len(a),solver='cholesky').fit(x[a],target[a]);err.append(np.mean((mdl.predict(x[b])-target[b])**2))
        scores.append(np.mean(err))
    scores=np.array(scores);weights=np.exp(-(scores-scores.min())/.06);weights/=weights.sum()
    return perms,weights


def wear_shapes(w,perms,weights):
    q=ce.geometry(len(w))[0];r=w-q@(q.T@w)
    r/=max(np.sqrt(np.mean(r.mean(1)**2)),1e-5)
    return sum(weight*r[:,per].T for per,weight in zip(perms,weights))


def predict(train,test,response):
    a=np.vstack(train);t=test.copy();mid=a.mean(0);sd=a.std(0)
    # Regularize scale by typical within-tool feature spread. Extrapolation is controlled
    # by sensor distance and ridge shrinkage, independent of validation-cutter identity.
    floor=.12*np.maximum(np.mean(abs(a),axis=0),.10)
    scale=np.maximum(sd,floor);a=(a-mid)/scale;t=(t-mid)/scale
    t=np.clip(t,-4,4);Y=np.vstack(response);avg=Y.mean(0)
    kernel=(a@a.T)/a.shape[1];kt=(t@a.T)/a.shape[1]
    out={}
    for lam,name in ((.12,'ridge'),(.85,'shrink')):
        coef=np.linalg.solve(kernel+np.eye(len(a))*lam,Y-avg);out[name]=(avg+kt@coef).mean(0)
    dist=np.mean((t[:,None]-a[None,:])**2,axis=-1);ww=np.exp(-np.minimum(dist,25))+.001
    out['neighbors']=((ww/ww.sum(1,keepdims=True))@Y).mean(0)
    return out


def estimate(source,target,hs,ht,flutes):
    desc=[];response=[];align=[]
    for raw,h,w in zip(source,hs,flutes):
        z,order=track(raw,h);desc.append(descriptors(z));p,weights=match(z,w[order]);response.append(wear_shapes(w,p,weights));align.append(weights.tolist())
    z,_=track(target,ht);dest=descriptors(z);out={}
    for f in dest:
        curves=predict([v[f] for v in desc],dest[f],response)
        for k,curve in curves.items():out[(f,k)]=ce.location(ce.projection(curve[:,None]).ravel())
    out['ensemble','median']=np.median(list(out.values()),axis=0)
    return out,align
