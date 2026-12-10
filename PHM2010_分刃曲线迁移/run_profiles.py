"""Use independently calibrated uncertainty radii for the two rotation-based evidence profiles."""
import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import phase_validation as phase
import profile_boundaries as profile
from run_curve import HERE,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary,reference
from shape_bridge import derived
from run_absolute import load
from wear_increments import geometry


def apply(h,p,peaks,radius):
    n=len(h);original=np.array([(p<j).sum() for j in (1,2)])
    delta=peaks-original;new=original+np.sign(delta)*np.maximum(abs(delta)-radius,0.)
    if np.array_equal(new,original) and (np.diff(p[np.argsort(h)])>=0).all():return p.copy(),original/n
    grid=geometry(n)[0];at=grid[np.argmin(np.sum(abs(grid-new),axis=1))];u=np.sort(h);b=(u[at-1]+u[at])/2;return np.digitize(h,b),b


def run(held):
    root=HERE/f'profiles_v2/C{held}';root.mkdir(parents=True,exist_ok=True);archive=HERE/f'paired/C{held}';last=HERE/f'increments/C{held}'
    for p in (archive,last):assert all(prior.sha(p/k)==v for k,v in load(p/'receipt.json')['outputs'].items())
    files=[Path(__file__),Path(phase.__file__),Path(profile.__file__),archive/'receipt.json',last/'receipt.json'];sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in files}
    if (root/'receipt.json').exists():
        r=load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,_,_=arrays();order=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=sensor_summary(mu,order)
    halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');pulses=np.load(HERE/'features/pulses.npy',mmap_mode='r')
    def canonical(ii):return ii[exp.old.anonymous_order(mu[ii],ss[ii])]
    def measure(table,ids,outer=False):
        idx=table.signal_row.to_numpy();ref=reference(ss[idx],ss[ids],table.tool.to_numpy(),table.stage_code.to_numpy(),table.wear.to_numpy())
        if outer and load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']=='boundary_calibrated':ref=derived(ss[idx],ss[ids],table,ref)
        views=phase.descriptors(halves,mu,table,ids,rank,pulses)
        _,trace=profile.estimate(views,table,ref);peaks=np.array([trace[j]['unlabelled_peak'] for j in (0,1)])
        return ref['ht'],peaks,trace
    errors=[];history=[]
    for t in np.unique(d):
        table=src[src.tool==t];val=src[src.tool!=t];ids=canonical(val.signal_row.to_numpy());_,est,_=measure(table,ids);truth=np.array([(val.stage_code.to_numpy()<j).sum() for j in (1,2)]);errors.append(est-truth);history.append(dict(donor=int(t),known=truth.tolist(),predicted=est.tolist()))
    # This radius comes solely from how far the method missed a true boundary on
    # either held source cutter. It is expressed in cuts on the common sampling grid.
    radius=np.max(np.abs(errors),axis=0);prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),source_cross_validation=history,radius=radius.tolist(),signature=sig));print('Source cross-cycle transition errors',held,history,radius.tolist(),flush=True)
    shuffled=np.random.default_rng(90256).permutation(te);ids=canonical(shuffled);restore=np.argsort(ids);h,peaks,trace=measure(src,ids,True);h=h[restore];out=dict(test=te,h=h);updates={}
    with np.load(last/'pred.npz') as z:
        np.testing.assert_allclose(h,z['h'],rtol=0,atol=1e-8);np.testing.assert_array_equal(te,z['test'])
        for seed in ('real',*SEEDS):
            p=z[f'full_{seed}'];pred,b=apply(h,p,peaks,radius);alt,_=apply(h,p,peaks,np.zeros(2));out[f'full_{seed}']=pred;out[f'svm_{seed}']=p;out[f'proposal_{seed}']=alt;updates[str(seed)]=int((pred!=p).sum())
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(h,b)
    prior.dump(root/'trace.json',dict(signal_profile=trace,changed=updates,generated_inputs={str(s):prior.sha(archive/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
