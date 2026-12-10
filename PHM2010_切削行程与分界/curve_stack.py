"""Calibrate optical-curve reconstruction using strictly cross-predicted donor trajectories."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import Ridge

import damage
from incumbent import ce
from wear_calibration import calibrate_channels, trajectory


def normalize_curve(z):
    v=gaussian_filter1d(np.asarray(z,float),2.,mode='nearest');scale=np.mean(v[-7:])-np.mean(v[:7]);spread=np.quantile(v,.9)-np.quantile(v,.1)
    if abs(scale)<max(spread*.12,1e-7):return np.linspace(0.,1.,len(z))
    return np.clip((v-np.mean(v[:7]))/scale,-.6,1.7)


def library(data,table,ids,ref):
    sr=table.signal_row.to_numpy();w=table.wear.to_numpy();hs=ref['hs'];ht=ref['ht'];a=data[sr].mean(1);b=data[ids].mean(1)
    assert len(table.tool.unique())==1
    s=trajectory(a,hs);t=trajectory(b,ht);target_w=trajectory(w[:,None],hs).ravel();curves={}
    # A pointwise sensor and a cumulative-rate sensor impose different
    # assumptions on how a force feature inherits wear-curve curvature.
    cal,linear=calibrate_channels([s],t,[target_w]);curves['calibrated']=cal;curves['response']=linear
    lo,mid,hi=np.quantile(s,[.1,.5,.9],axis=0);scale=np.maximum(hi-lo,.0001);xs=np.clip((s-mid)/scale,-6,6);xt=np.clip((t-mid)/scale,-6,6)
    u=np.linspace(0.,1.,len(s));truth=normalize_curve(target_w);residual=truth-u
    total=abs(damage.correlation(xs,truth));curvature=abs(damage.correlation(xs,residual));chosen=np.argsort(total+.5*curvature,kind='stable')[-min(40,len(total)):]
    def design(x):
        z=x[:,chosen];return np.column_stack((z,np.tanh(1.5*z),z*np.tanh(z)))
    for label,goal in [('absolute',truth),('residual',residual)]:
        reg=Ridge(alpha=.25*len(s),solver='cholesky').fit(design(xs),goal);v=reg.predict(design(xt));curves[label]=v if label=='absolute' else v+u
    _,detail=damage.estimate(data,table,ids,ref)
    for key,v in detail.items():curves['dose/'+key]=np.array(v['relative_wear'])
    # Arrays are restored to per-record order before different single-source
    # health rankings are combined. Cutter row IDs play no role in either fit.
    back=np.argsort(np.argsort(ht,kind='stable'));return np.stack([normalize_curve(v)[back] for v in curves.values()],axis=1)


def projected(curves,h):
    seq=curves[np.argsort(h,kind='stable')];seq=gaussian_filter1d(median_filter(seq,size=(3,1),mode='nearest'),2.,axis=0,mode='nearest')
    return np.column_stack([normalize_curve(v) for v in seq.T])


def fit(source,truth,mask,strength,contrast):
    n=len(truth[0]);u=np.linspace(0.,1.,n);bias=np.stack([u*(1-u)*np.cos(k*np.pi*u) for k in range(6)],axis=1)
    designs=[];goals=[]
    for curve,y in zip(source,truth):
        designs.append(np.column_stack((curve-u[:,None],bias)));goals.append(y-u)
    if contrast:
        designs.append(1.6*(designs[0]-designs[1]));goals.append(1.6*(goals[0]-goals[1]))
    a=np.vstack([z[mask] for z in designs]);b=np.concatenate([y[mask] for y in goals]);p=source[0].shape[1]
    prior=np.r_[np.full(p,1./p),np.zeros(bias.shape[1])];gram=a.T@a/len(a);reg=np.r_[np.full(p,strength*.012),strength*.035*(1+np.arange(bias.shape[1])**2)]
    # Fit deviations from the equal-weight estimate. The intercept curve is
    # age-dependent only through anonymous rank and vanishes at both ends.
    beta=prior+np.linalg.solve(gram+np.diag(reg),a.T@(b-a@prior)/len(a));return u,bias,beta


def predict(params,curve):
    u,bias,beta=params;return u+np.column_stack((curve-u[:,None],bias))@beta


SETTINGS=[(strength,contrast) for strength in (.1,1.,6.) for contrast in (False,True)]


def cross_validation(series,truth):
    n=len(series[0]);time=np.arange(n);fold=(time//21)%5;curves=[{},{}];risk={}
    for s in SETTINGS:
        pred=[np.empty(n),np.empty(n)]
        for j in range(5):
            mask=np.convolve((fold==j).astype(int),np.ones(19,dtype=int),mode='same')==0
            params=fit(series,truth,mask,*s)
            for i,z in enumerate(series):pred[i][fold==j]=predict(params,z)[fold==j]
        for i in range(2):curves[i][s]=pred[i]
        risk[s]=[float(np.sqrt(np.mean((p-y)**2))) for p,y in zip(pred,truth)]
    return curves,risk


def evidence(curve,thresholds):
    v=gaussian_filter1d(isotonic_regression(curve,increasing=True),2.,mode='nearest');q=len(v);knots=np.rint(ce.geometry(q)[-1]*q).astype(int)
    shape=damage.stable(ce.projection(v[:,None]).ravel());scaled=(v-v[0])/max(v[-1]-v[0],.005);level=damage.stable(-np.sum((scaled[knots]-thresholds)**2,axis=1))
    return {'shape':shape,'threshold':level,'both':(shape+level)/2.}
