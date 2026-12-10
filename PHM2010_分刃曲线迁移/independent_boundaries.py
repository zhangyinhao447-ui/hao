"""Estimate both change points from tensor pairs before any target-stage registration."""
import numpy as np
import paired_tensor as pair
import transition_pairs as tp
from run_curve import exp


def observations(mu,half_mean,diff,table,ids,rank,strength):
    rows=table.signal_row.to_numpy();y=table.stage_code.to_numpy();d=table.tool.to_numpy()
    f=exp.tensors_for_fold(mu,half_mean,rows,ids,y,d,rank)
    return pair.train(f,diff[np.r_[rows,ids]],y,d,strength)


def transitions(x,t,ref,labels):
    groups=ref['source_rows'];donors=[(tp.measurements(x[idx],ref['hs'][idx]),labels[idx]) for idx in groups];test=tp.measurements(t,ref['ht'])
    def relative(group):
        result=group.copy();a=np.split(group['data'],5,axis=1)
        # Signed differences and their local flank controls retain a change in shape
        # without requiring early/middle to occur at a common absolute force or age.
        delta,absolute,curvature,outside,_=a;scale=.20+absolute+.5*abs(outside)
        result['data']=np.column_stack((delta/scale,curvature/scale,(delta-outside)/scale,abs(curvature)/scale))
        return result
    signals={}
    for mode in ('levels','local'):
        s=donors if mode=='levels' else [(relative(z),yy) for z,yy in donors];dest=test if mode=='levels' else relative(test)
        for boundary in (0,1):
            z=tp.pair_score(s,dest,boundary);n=len(t);curves=[]
            for lag in tp.LAGS:
                use=dest['group']==lag;left=dest['left'][use]+1;right=dest['right'][use]+1
                score=np.bincount(left,weights=z[use],minlength=n+2)-np.bincount(right,weights=z[use],minlength=n+2)
                count=np.bincount(left,minlength=n+2)-np.bincount(right,minlength=n+2)
                curves.append((score.cumsum()/np.maximum(count.cumsum(),1))[:n+1])
            signals[mode,boundary]=np.mean(curves,axis=0)
    return {k:np.column_stack([signals[k,j] for j in (0,1)]) for k in ('levels','local')}


def scores(h,margin,p,signal,old_strength):
    n=len(h);order=np.argsort(h,kind='stable');z=margin-margin.mean(1,keepdims=True);z=z/max(np.sqrt(np.mean(z*z)),.10)+.65*(np.eye(3)[p]-1/3)
    prefix=np.vstack((np.zeros(3),z[order].cumsum(0)));point=np.column_stack((prefix[:,0]-prefix[:,1],prefix[:,1]-prefix[:,2]))
    return normalize(point)+old_strength*normalize(signal)


def normalize(z):
    n=len(z)-1;lo,center,hi=np.quantile(z[40:n-39],[.1,.5,.9],axis=0);return (z-center)/np.maximum(hi-lo,.1)


def classify(h,score):
    n=len(h);hh=np.sort(h,kind='stable');cut=np.flatnonzero(np.diff(hh)>0)+1
    i,j=np.meshgrid(cut,cut,indexing='ij');ok=(i>=40)&(j-i>=40)&(n-j>=40);i,j=i[ok],j[ok];k=np.argmax(score[i,0]+score[j,1]);loc=np.array([i[k],j[k]]);bounds=(hh[loc-1]+hh[loc])/2
    return np.digitize(h,bounds),bounds
