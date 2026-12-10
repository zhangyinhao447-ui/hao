"""Validate extrapolation using measured source histories facing the anonymous query."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_dilation
from scipy.spatial.distance import cdist

import damage
import history_calibration as hist
from incumbent import ce


def standardize(source,target):
    a=np.concatenate(source)
    center=np.median(a,axis=0)
    scale=np.maximum(np.quantile(a,.9,axis=0)-np.quantile(a,.1,axis=0),.002*np.maximum(abs(center),1.e-4))
    return [np.clip((v-center)/scale,-6.,6.) for v in source],np.clip((target-center)/scale,-6.,6.)


def metric(a,b):
    # Robust per-component distance caps the influence of a lone saturated sensor.
    return np.mean(np.minimum((a-b)**2,9.),axis=-1)


def support(source,target):
    # Treat a source as an unseen domain and measure its distance to the other
    # donor's full record. Include modest observed endpoint truncation, without
    # allowing a history cropped by a full phase to define the in-support tail.
    ranges=hist.schedules(315)
    full_like=(ranges[:,0]<=.125*314)&(ranges[:,-1]>=.875*314)
    held=np.r_[metric(source[0][full_like],source[1][0]),metric(source[1][full_like],source[0][0])]
    dist=min(float(metric(target[0],v[0])) for v in source)
    return float((1.+np.sum(held>=dist))/(1.+len(held))),dist,float(np.max(held))


def partitions(source,target):
    # Each split removes nearby start/end pairs to limit interpolation between almost
    # identical validation and training sub-histories. The target supplies no labels.
    center=np.mean([v[0] for v in source],axis=0)
    direction=target[0]-center
    direction/=max(np.linalg.norm(direction),1.e-6)
    for frac in (.20,.35):
        train=[];valid=[]
        for v in source:
            project=(v-center)@direction
            hold=np.zeros(len(v),bool);hold[np.argsort(project,kind='stable')[-int(frac*len(v)):]]=True
            protected=binary_dilation(hold.reshape(10,10),iterations=1).ravel()
            train.append(np.flatnonzero(~protected))
            valid.append(np.flatnonzero(hold))
        if min(map(len,train))>=10:
            yield train,valid
    # Extrapolating with two cutters and extrapolating with one cutter are distinct
    # tasks. Reciprocal validation contributes a separate, physical-cutter error.
    all_rows=np.arange(len(source[0]))
    yield [all_rows,np.array([],int)],[np.array([],int),all_rows]
    yield [np.array([],int),all_rows],[all_rows,np.array([],int)]


def predictions(src,labels,train,test):
    x=[v[idx] for v,idx in zip(src,train) if len(idx)]
    y=[v[idx] for v,idx in zip(labels,train) if len(idx)]
    corr=np.stack([np.column_stack([damage.correlation(a,b[:,j]) for j in (0,1)]) for a,b in zip(x,y)])
    retain=np.maximum(np.min(corr*np.sign(corr.mean(0)),axis=0),0.).max(1)
    sel=np.argsort(retain,kind='stable')[-min(112,len(retain)):]
    joined=np.vstack(x)[:,sel];xt=test[:,sel]
    weights=np.concatenate([np.where(idx==0,6.,1.)/len(idx) for idx in train if len(idx)])
    weights/=weights.sum()
    response=np.vstack(y)
    mean_x=weights@joined;mu=weights@response
    joined=joined-mean_x;xt=xt-mean_x
    gram=joined@joined.T/joined.shape[1]
    cross=xt@joined.T/joined.shape[1]
    distance=cdist(joined,joined,'sqeuclidean')/joined.shape[1]
    dt=cdist(xt,joined,'sqeuclidean')/joined.shape[1]
    width=max(.02,np.quantile(distance,.65))
    result={}
    for name,a,b in [('linear',gram,cross),('mixed',.60*gram+.40*np.exp(-distance/width),.60*cross+.40*np.exp(-dt/width))]:
        av=weights@a
        a=a-av-av[:,None]+weights@av
        b=b-av-(b@weights)[:,None]+weights@av
        for reg in (.003,.015,.075,.25):
            flat=mu+b@np.linalg.solve(a+np.diag(reg/weights),response-mu)
            curve=PchipInterpolator(np.linspace(0.,1.,21),flat[:,2:].T)(np.linspace(0.,1.,315))
            knots=ce.geometry(315)[-1][np.argmax(ce.projection(curve),axis=0)]
            result[(name,reg,'stage')]=np.clip(flat[:,:2],0.,1.)
            result[(name,reg,'curve')]=knots
    return result


def fit(views, table, f):
    opt=[hist.labels(g.sort_values('run').wear.to_numpy()) for _,g in table.groupby('tool',sort=True)]
    coords=hist.schedules(len(f.ids))
    records={}
    for v,x in views.items():
        input_source=[hist.describe(x[g.sort_values('run').signal_row.to_numpy()],coords) for _,g in table.groupby('tool',sort=True)]
        test=hist.describe(x[f.ids][np.argsort(f.ref['ht'],kind='stable')],coords[:1])
        for descriptor in ('amplitude','shape'):
            s,t=standardize([a[descriptor] for a in input_source],test[descriptor])
            pvalue,distance,support_high=support(s,t)
            full=predictions(s,opt,[np.arange(len(a)) for a in s],t)
            risks={k:[] for k in full}
            for tr,va in partitions(s,t):
                test_data=np.vstack([a[idx] for a,idx in zip(s,va) if len(idx)])
                expected=np.vstack([a[idx,:2] for a,idx in zip(opt,va) if len(idx)])
                pred=predictions(s,opt,tr,test_data)
                pairwise=len(tr[0])==0 or len(tr[1])==0
                for k,h in pred.items():
                    error=abs(h-expected)
                    if pairwise:
                        # Actual full-cutter error receives explicit weight.
                        loss=.60*error[0]+.40*error.mean(0)
                    else:
                        parts=np.split(error,[len(va[0])])
                        loss=.5*error.mean(0)+.5*np.maximum(parts[0].mean(0),parts[1].mean(0))
                    risks[k].append((pairwise,loss))
            for k,z in full.items():
                errors=risks[k]
                local=[a for reciprocal,a in errors if not reciprocal]
                if not local:
                    local=[a for _,a in errors]
                records[(v,descriptor,*k)]=dict(q=z[0],support=pvalue,dist=distance,range=support_high,
                    outside=np.mean(local,axis=0),between=np.max([a for reciprocal,a in errors if reciprocal],axis=0))
    return records


def decide(rows,prior,variant):
    values=list(rows.values())
    probability=float(np.median([v['support'] for v in values]))
    if variant=='tail':
        gain=float(probability<=.05)
    elif variant=='smooth':
        gain=float(np.clip((.25-probability)/.20,0.,1.))
    else:
        gain=1.
    loss=np.stack([(.80*v['outside']+.20*v['between']) if variant!='pooled' else .5*(v['outside']+v['between']) for v in values])
    weight=np.exp(-np.clip((loss-loss.min(0))/.025,0.,40.))
    weight/=weight.sum(0)
    estimate=weight.T@np.stack([v['q'] for v in values])
    proposed=np.diag(estimate)
    return (1.-gain)*prior+gain*proposed,dict(support=probability,gain=gain,estimate=proposed.tolist(),dominant=[list(list(rows)[int(i)]) for i in np.argmax(weight,axis=0)])
