"""Use optically measured donor flute histories to calibrate a complete cutter."""
from itertools import combinations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment

import history_calibration as hist
from incumbent import ce
from flute_history import track,match


SUBSETS = [q for size in (1,2,3) for q in combinations(range(3),size)]
INDEX = np.arange(100).reshape(10,10)[np.ix_([0,2,4,6,8,9],[0,2,4,6,8,9])].ravel()


def tracks(z,h):
    center,order=track(z,h)
    halves=[]
    for j in (0,1):
        view,half_order=track(z[:,j:j+1],h)
        np.testing.assert_array_equal(order,half_order)
        scale=np.maximum(np.std(center,axis=(0,1)),.1)
        dist=np.mean(((center[:,:,None,:]-view[:,None,:,:])/scale)**2,axis=-1)
        permutations=np.stack([linear_sum_assignment(c)[1] for c in dist])
        halves.append(np.take_along_axis(view,permutations[:,:,None],axis=1))
    return np.stack(halves,axis=1),center,order


def signals(x,subset):
    whole=x.mean(2)
    group=x[:,:,subset,:].mean(2)
    difference=group-whole
    return np.concatenate((group,whole,difference),axis=2)


def optical_labels(aggregate, widths):
    n=len(aggregate)
    rr=hist.schedules(n)
    parent=hist.sample(aggregate[:,None],rr)[...,0]
    optical=hist.sample(widths[:,None],rr)[...,0]
    knots=ce.geometry(n)[-1][np.argmax(ce.projection(optical.T),axis=0)]
    ix=np.rint(n*knots).astype(int)
    critical=np.take_along_axis(optical,ix,axis=1)
    share=np.mean(optical[:,:,None]<critical[:,None,:],axis=1)
    # A common optical scale ensures that averaging all three measured edge
    # trajectories recovers the observed cutter average, including its curvature.
    relative=(optical-parent.min(1)[:,None])/np.maximum(np.ptp(parent,axis=1)[:,None],1.e-5)
    samples=np.rint(np.linspace(0,n-1,21)).astype(int)
    return np.column_stack((share,relative[:,samples]))


def estimate(data,table,ids,ref,width_table):
    n=len(ids)
    ranges=hist.schedules(n)
    sources=[]
    match_weights=[]
    for rows in ref['source_rows']:
        g=table.iloc[rows]
        true_width=width_table.loc[g.signal_row.to_numpy()].to_numpy()
        assert np.isfinite(true_width).all()
        z,center,order=tracks(data[g.signal_row.to_numpy()],ref['hs'][rows])
        perms,weights=match(center,true_width[order])
        assigned=sum(w*true_width[order][:,p] for p,w in zip(perms,weights))
        np.testing.assert_allclose(assigned.mean(1),g.wear.to_numpy()[order],atol=1.e-6)
        match_weights.append(weights.tolist())
        chronological=np.argsort(g.run.to_numpy()[order],kind='stable')
        z=z[chronological];assigned=assigned[chronological]
        parent=assigned.mean(1)
        for subset in SUBSETS:
            inputs=hist.describe(signals(z,subset),ranges[INDEX])
            labels=optical_labels(parent,assigned[:,subset].mean(1))[INDEX]
            sources.append((subset,inputs,labels))
    target,_,_=tracks(data[ids],ref['ht'])
    xt=[hist.describe(signals(target,q),ranges) for q in [(0,),(1,),(2,),(0,1,2)]]
    grids=ce.geometry(n)[-1]
    returned={'whole':{},'subsets':{},'per_flute':{}}
    for part in ('all','cutter'):
        chosen=[s for s in sources if part=='all' or len(s[0])==3]
        for descriptor in ('amplitude','shape'):
            target_stack=np.vstack([a[descriptor] for a in xt])
            preds=hist.regress([a[1][descriptor] for a in chosen],target_stack,[a[2] for a in chosen])
            for model,flat in preds.items():
                result=flat.reshape(4,len(ranges),23)
                options=[('whole',result[3])] if part=='cutter' else [('subsets',result[3]),('per_flute',result[:3].mean(0))]
                for key,est in options:
                    curves=PchipInterpolator(np.linspace(0,1,21),est[:,2:].T)(np.linspace(0,1,n))
                    stage_knots=grids[np.argmax(ce.projection(curves),axis=0)]
                    returned[key][descriptor+'/'+model+'/stage']=np.clip(est[:,:2],0.,1.)
                    returned[key][descriptor+'/'+model+'/curve']=stage_knots
    return returned,match_weights
