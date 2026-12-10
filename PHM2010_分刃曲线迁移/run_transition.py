"""Predict stage changes between pairs of records in the independently reproduced paired Tucker coordinates."""
import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import paired_tensor as pair
import transition_pairs as transitions
import calibrate_decisions as old
from run_curve import HERE,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary,score_knots
from transfer_fix import transport


def paired_coordinates(mu,legacy,orders,half_mean,diff,table,ids,keys,rank,cfg,choice,setting,held,route):
    tr=table.signal_row.to_numpy();y=table.stage_code.to_numpy();d=table.tool.to_numpy();tensor={'legacy':legacy,'orders':orders}[choice['view']]
    if route=='boundary_calibrated':
        err=np.asarray(old.load(ce.OLD/f'consensus/force/C{held}/source_lock.json')['signed_cv_errors']);x,v,ref,b,bias=old.backup(mu,tensor,orders,tr,ids,table,keys,rank,cfg,choice,err)
    else:x,v,ref,b,bias=old.primary(mu,tensor,orders,tr,ids,table,keys,rank,cfg,choice,route=='anchored')
    f=exp.tensors_for_fold(mu,half_mean,tr,ids,y,d,rank);a,t=pair.train(f,diff[np.r_[tr,ids]],y,d,setting[0]);a=transport(a,t,ref,b,1.)
    w=f.weights/f.weights.sum();s=a[:,3:];z=x[:,3:];m=w@s;mx=w@z;u,_,vt=np.linalg.svd(((s-m)*w[:,None]).T@(z-mx),full_matrices=False);rot=u@vt;factor=setting[1]
    source=x.copy();target=v.copy();source[:,3:]=(1-factor)*z+factor*((s-m)@rot+mx);target[:,3:]=(1-factor)*v[:,3:]+factor*((t[:,3:]-m)@rot+mx)
    return source,target,ref,bias


def run(held):
    root=HERE/f'transition/C{held}';root.mkdir(parents=True,exist_ok=True);pr=HERE/f'paired/C{held}'
    verified=old.load(pr/'receipt.json');assert all(prior.sha(pr/k)==v for k,v in verified['outputs'].items());setting=old.load(pr/'lock.json')['selected']
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,_=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];summary=sensor_summary(mu,orders)
    old_dir=ce.OLD/f'safe/force/C{held}';first=ce.OLD/f'revised/force/C{held}/lock.json';choice=old.load(first)['choice'];route=old.load(old_dir/'lock.json')['selected']
    sources=(Path(__file__),Path(transitions.__file__),Path(pair.__file__),pr/'receipt.json',first,old_dir/'lock.json');sig={str(p.relative_to(HERE.parent)):prior.sha(p) for p in sources}
    if (root/'receipt.json').exists():
        r=old.load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');average=halves.mean(1);diff=halves[:,0]-halves[:,1];strengths=(0.,.15,.4,1.,2.5)
    def encode(table,ids,route):return paired_coordinates(mu,legacy,orders,average,diff,table,ids,keys,rank,cfg,choice,setting,held,route)
    def canonical(rows,aux):return rows[exp.old.anonymous_order(mu[rows],aux[rows])]
    cv=[]
    for k in np.unique(d):
        train=src[src.tool==k];test=src[src.tool!=k].set_index('signal_row');ids=canonical(test.index.to_numpy(),orders[:,:,-1,-1]);yt=train.stage_code.to_numpy();x,v,ref,bias=encode(train,ids,None);m,p=old.original(x,v,yt,train.tool.to_numpy(),keys,cfg,bias)
        ev=transitions.evidence(x,v,ref,yt);target=test.loc[ids,'stage_code'].to_numpy();cv.append([100*np.mean((p if g==0 else transitions.choose(ref,m,p,ev,g)[0])==target) for g in strengths])
    cv=np.stack(cv);value=.5*(cv.mean(0)+cv.min(0));nonzero=1+int(np.argmax(value[1:]));okay=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);ix=okay[np.argmax(value[okay])]
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),source_accuracy=cv.tolist(),strengths=strengths,proposal=strengths[nonzero],chosen=strengths[ix],rank=rank,keys=keys,signature=sig));print('Source straddle validation',held,strengths[ix],cv[:,[0,nonzero]].round(2).tolist(),flush=True)
    tmp=np.random.default_rng(7421).permutation(te);ids=canonical(tmp,summary if route=='boundary_calibrated' else orders[:,:,-1,-1]);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te)
    x,v,ref,bias=encode(src,ids,route);ev=transitions.evidence(x,v,ref,y);h=ref['ht'];out=dict(test=te,h=h[restore],crossing_evidence=ev);changes={}
    with np.load(pr/'pred.npz') as archive:
        for s in ('real',*SEEDS):
            fake=None
            if s!='real':
                with np.load(pr/f'features_{s}.npz') as f:fake=f['anchor'],f['core']
            margin,p=old.original(x,v,y,d,keys,cfg,bias,fake);np.testing.assert_array_equal(p[restore],archive[f'full_{s}']);proposal,_=transitions.choose(ref,margin,p,ev,strengths[nonzero]);dest,b=(transitions.choose(ref,margin,p,ev,strengths[ix]) if ix else (p,score_knots(h,np.eye(3)[p])))
            out[f'full_{s}']=dest[restore];out[f'proposal_{s}']=proposal[restore];out[f'svm_{s}']=p[restore];changes[str(s)]=int((dest!=p).sum())
            if s=='real':
                out['bounds']=b;out['landmark']=np.digitize(h,b)[restore]
    prior.dump(root/'trace.json',dict(changed_vs_paired=changes,generated_inputs={str(s):prior.sha(pr/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
