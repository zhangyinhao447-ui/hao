"""Infer target wear from measured differences between tools at the same observable progress."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from sklearn.isotonic import isotonic_regression

from damage import stable
from incumbent import ce


ESTIMATORS=('ridge','local')
SETTINGS=[(frame,unit,estimator) for frame in ('shared_scale','tool_scale') for unit in ('micrometres','fraction') for estimator in ESTIMATORS]


def measured(x,h):
    order=np.argsort(h,kind='stable')
    s=median_filter(x[order],size=(5,1,1),mode='nearest')
    return gaussian_filter1d(s,3,axis=0,mode='nearest'),order


def calibrated(observed,frame):
    scale=[]
    for x in observed:
        lo,hi=np.quantile(x.mean(1),[.1,.9],axis=0);noise=np.median(abs(x[:,0]-x[:,1]),axis=0)
        scale.append(np.maximum(hi-lo+2*noise,1e-5))
    donor_scale=np.mean(scale[:2],axis=0);out=[]
    for x,own in zip(observed,scale):
        unit=donor_scale if frame=='shared_scale' else own
        z=np.clip((x-np.median(x[:9].mean(1),axis=0))/unit,-7.,7.)
        feature=np.concatenate((z,20*np.gradient(gaussian_filter1d(z,6,axis=0),axis=0)),axis=2)
        out.append(feature)
    return out


def optics(wear,labels,order,unit):
    fraction=(wear-wear.min())/max(wear.max()-wear.min(),1.)
    q=np.array([fraction[labels>=j].min() for j in (1,2)])
    series=wear/100. if unit=='micrometres' else fraction
    return gaussian_filter1d(series[order],2.,mode='nearest'),q


def regress(difference,y,query,train):
    # Antisymmetry is explicit: a swap of source A and source B reverses each
    # measured difference and the inferred wear difference. There is no intercept.
    x=difference.mean(1);noise=np.median(abs(difference[train,0]-difference[train,1]),axis=0)
    scale=np.sqrt(np.mean(x[train]**2,axis=0)+noise**2+.06**2)
    x=x/scale;z=query.mean(1)/scale
    cross=x[train].T@y[train]/np.maximum(np.linalg.norm(x[train],axis=0)*np.linalg.norm(y[train]),1e-8)
    use=np.argsort(abs(cross),kind='stable')[-min(28,len(cross)):];x=x[:,use];z=z[:,use]
    tr=x[train];delta=y[train];g=tr.T@tr/len(tr);coefficient=np.linalg.solve(g+np.eye(len(g))*.8,tr.T@delta/len(tr));ridge=z@coefficient
    # Locally weighted calibration of each scalar response. Uncertainty from
    # the two actual measurement halves enters the source feature scale above.
    t=np.arange(len(x));kernel=np.exp(-.5*((t[:,None]-t[train])/(len(t)*.13))**2);kernel/=kernel.sum(1,keepdims=True)
    prod=kernel@(tr*delta[:,None]);xx=kernel@(tr*tr);yy=kernel@(delta*delta);slope=prod/(xx+.30)
    score=(prod**2)/np.maximum((xx+.12)*(yy[:,None]+.001),1e-8);wt=score**2;weights=wt/np.maximum(wt.sum(1,keepdims=True),1e-8)
    local=np.sum(weights*slope*z,axis=1)
    return dict(ridge=ridge,local=local)


def surface(curve,fractions):
    curve=gaussian_filter1d(isotonic_regression(curve,increasing=True),2.,mode='nearest');n=len(curve)
    k=np.rint(ce.geometry(n)[-1]*n).astype(int);bend=stable(ce.projection(curve[:,None]).ravel())
    relative=(curve-curve[0])/max(curve[-1]-curve[0],.01);cross=stable(-np.sum((relative[k]-fractions)**2,axis=1))
    return {'geometry':bend,'level':cross,'mixed':.5*(bend+cross)}


def out_of_block(data,groups,hs,wear,stages):
    seq=[];orders=[]
    for ii in groups:
        v,o=measured(data[ii],hs[ii]);seq.append(v);orders.append(o)
    n=len(seq[0]);time=np.arange(n);blocks=(time//21)%5
    excluded=[np.convolve((blocks==j).astype(int),np.ones(17,dtype=int),mode='same')==0 for j in range(5)]
    curves=[{},{}];quality={};thresholds={}
    for frame in ('shared_scale','tool_scale'):
        xa,xb=calibrated(seq,frame);diff=xa-xb
        for unit in ('micrometres','fraction'):
            pairs=[optics(wear[g],stages[g],o,unit) for g,o in zip(groups,orders)];y1,y2=[p[0] for p in pairs];change=y1-y2
            predicted={k:np.empty(n) for k in ESTIMATORS}
            for j in range(5):
                estimates=regress(diff,change,diff,excluded[j])
                for key in ESTIMATORS:predicted[key][blocks==j]=estimates[key][blocks==j]
            for key in ESTIMATORS:
                name=(frame,unit,key);df=predicted[key];quality[name]=float(np.sqrt(np.mean((df-change)**2))/max(np.sqrt(np.mean(change**2)),1e-6))
                for i,curve in enumerate((y2+df,y1-df)):
                    back=np.argsort(orders[i]);curves[i][name]=curve[back]
                thresholds[name]=[pairs[1][1],pairs[0][1]]
    return curves,thresholds,quality


def target_curves(data,rows,ids,ref,wear,labels):
    groups=ref['source_rows'];seq=[];orders=[]
    for idx in groups:
        z,o=measured(data[rows[idx]],ref['hs'][idx]);seq.append(z);orders.append(o)
    seq.append(measured(data[ids],ref['ht'])[0]);results={};limits={}
    for frame in ('shared_scale','tool_scale'):
        a,b,t=calibrated(seq,frame);diff=a-b;mask=np.ones(len(t),dtype=bool)
        for unit in ('micrometres','fraction'):
            pairs=[optics(wear[idx],labels[idx],o,unit) for idx,o in zip(groups,orders)]
            left,right=[q[0] for q in pairs];y=left-right
            da=regress(diff,y,t-a,mask);db=regress(diff,y,t-b,mask)
            for key in ESTIMATORS:
                name=(frame,unit,key);results[name]=.5*(left+da[key]+right+db[key]);limits[name]=.5*(pairs[0][1]+pairs[1][1])
    return results,limits
