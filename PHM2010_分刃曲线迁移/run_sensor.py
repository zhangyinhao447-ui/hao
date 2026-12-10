"""Lock the force-response calibration and the formal two-candidate rule before scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_curve as base
import wear_calibration as wc
from run_curve import ce, HERE, CACHE, PREVIOUS, split, arrays, prior, exp, metrics


def load(path):return json.loads(path.read_text(encoding='utf8'))


def run(held):
    root=HERE/f'calibrated/C{held}';root.mkdir(parents=True,exist_ok=True)
    old=HERE/f'structured/C{held}';old_lock=load(old/'lock.json')
    tr,te,src,y,d,keys,rank,cfg=split(held)
    flutes=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True)
    src=pd.concat((src,flutes),axis=1)
    mu,legacy,waves=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3]
    tooth=np.load(HERE/'features/teeth.npy',mmap_mode='r');t=np.load(HERE/'features/tensor.npy',mmap_mode='r')
    geom=np.load(HERE/'features/geometry.npy',mmap_mode='r')
    feat=ce.views(mu,orders,tooth,t);feat['edge']=np.concatenate((tooth,geom),axis=-1)
    feat['geometry']=np.column_stack((geom.reshape(len(geom),-1),geom.mean(1)))
    physical=old_lock['settings'];tensor={'orders':orders,'legacy':legacy}[physical['view']]
    def anon(ii):return ii[exp.old.anonymous_order(mu[ii],feat['joint'][ii])]
    def estimate(train,test):
        hh,opts=wc.estimate(*base.bundle(train,feat,test));return base.reference(train,hh[:-1],hh[-1]),opts
    cv=[]
    for donor in sorted(src.tool.unique()):
        train=src[src.tool==donor];val=src[src.tool!=donor].set_index('signal_row');test=anon(val.index.to_numpy())
        ref,opt=estimate(train,test);truth=val.loc[test,'stage_code'].to_numpy()
        cv.append(dict(train=train,test=test,truth=truth,options=opt,ref=ref,truth_bounds=np.array([(truth<k).mean() for k in (1,2)])))
    opts=sorted(cv[0]['options'])
    # The two source validation directions have equal standing. Keep separate risks for the two transitions.
    err=np.array([[abs(r['options'][k]-r['truth_bounds']) for k in opts] for r in cv]);risk=.5*(err.mean(0)+err.max(0))
    w=np.exp(-(risk-risk.min(0))/.03);w/=w.sum(0)
    records=[]
    for r in cv:
        train,ht=r['train'],r['ref']['ht'];b=base.estimate_bounds(r['options'],opts,w)
        x,v,_=base.projected(mu,tensor,train,r['test'],r['ref'],b,keys,rank,cfg,physical['normalize'])
        margin=base.svm_margins(x,v,train.stage_code.to_numpy(),keys,cfg,ht,b)
        scores=[]
        for beta in base.STRENGTH:
            m=metrics(r['truth'],base.classify(margin,ht,b,beta));scores.append(.6*m['acc']+.4*m['macro'])
        records.append(dict(donor=int(train.tool.iloc[0]),bounds=b.tolist(),truth_bounds=r['truth_bounds'].tolist(),scores=scores))
    def robust(records):
        v=np.stack([z['scores'] for z in records]);return .6*v.mean(0)+.4*v.min(0)
    score=robust(records);beta=base.STRENGTH[int(np.argmax(score))]
    # Fixed selection rule: choose using donor validation only, with a 1 point margin for switching.
    old_score=float(np.max(robust(old_lock['source_folds'])));new_score=float(np.max(score))
    choice='calibrated' if new_score>old_score+1. else 'structured'
    files=[Path(__file__),Path(wc.__file__),Path(base.__file__),Path(ce.__file__),HERE/'features/geometry.json',old/'lock.json']
    sig={str(p.relative_to(HERE.parent)):prior.sha(p) for p in files}
    if (root/'receipt.json').exists():
        saved=load(root/'receipt.json');assert sig==saved['signature'] and all(prior.sha(root/k)==v for k,v in saved['outputs'].items());return
    prior.dump(root/'lock.json',dict(source_folds=records,sources=np.unique(d).tolist(),stage_weight=beta,
               candidates=[dict(method='/'.join(k),risk=r.tolist(),weight=ww.tolist()) for k,r,ww in zip(opts,risk,w)],
               structured_cv=old_score,calibrated_cv=new_score,formal=choice,signature=sig))
    print('Locked before target inference',held,choice,old_score,new_score,beta,flush=True)
    target=anon(te);restore=np.argsort(target);np.testing.assert_array_equal(target[restore],te)
    ref,opt=estimate(src,target);ht=ref['ht'];bounds=base.estimate_bounds(opt,opts,w)
    x,v,trace=base.projected(mu,tensor,src,target,ref,bounds,keys,rank,cfg,physical['normalize'])
    raw=base.svm_margins(x,v,y,keys,cfg,ht,bounds)
    out=dict(test=te,h=ht[restore],bounds=bounds,landmark=np.digitize(ht,bounds)[restore],
             full_real=base.classify(raw,ht,bounds,beta)[restore],svm_real=base.classify(raw,ht,bounds,0)[restore])
    prior.dump(root/'trace.json',dict(bounds=bounds.tolist(),curve_estimates={'/'.join(k):v.tolist() for k,v in opt.items()},**trace))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','wear_fraction','time_fraction'):
            np.testing.assert_array_equal(np.concatenate([v[k] for v in banks[1]]),plan[k])
    for seed in base.SEEDS:
        anchor,core,spectrum,step,log=prior.head.train_source_generation(x,y,keys,*banks,seed)
        raw=base.svm_margins(x,v,y,keys,cfg,ht,bounds,(anchor,core))
        out[f'full_{seed}']=base.classify(raw,ht,bounds,beta)[restore];out[f'svm_{seed}']=base.classify(raw,ht,bounds,0)[restore]
        np.savez_compressed(root/f'features_{seed}.npz',anchor=anchor,core=core,spectrum=spectrum,step=step)
        prior.dump(root/f'train_{seed}.json',log);print('Matched late generation',held,seed,len(anchor),flush=True)
    np.savez_compressed(root/'pred.npz',**out)
    outputs=['pred.npz','lock.json','trace.json',*[f'features_{s}.npz' for s in base.SEEDS],*[f'train_{s}.json' for s in base.SEEDS]]
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held)
