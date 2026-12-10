"""Source-only calibration, transductive alignment, and the original late-only two-stage GAN."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import curve_evidence as ce
from common_phm import split, arrays, prior, PREVIOUS, four, exp, CACHE
from transfer_fix import coordinates, shared, teacher, screen, transport
from pair_readout import margins, metrics

HERE=Path(__file__).resolve().parent
SEEDS=four.SEEDS
FAMILY_PRIOR={'orders':1.,'tooth':1.,'joint':1.,'ensemble':2.}
STRENGTH=(0.,.6,1.5,3.)


def bundle(table, features, identifiers):
    groups = [g.sort_values('run') for _,g in table.groupby('tool',sort=True)]
    return ([{k:v[g.signal_row.to_numpy()] for k,v in features.items()} for g in groups],
            {k:v[identifiers] for k,v in features.items()},
            [g.run.to_numpy() for g in groups], [g.wear.to_numpy() for g in groups],
            [g[['flute_1','flute_2','flute_3']].to_numpy() for g in groups])


def reference(src, groups, ht):
    rows = [np.flatnonzero(src.tool.to_numpy()==d) for d in sorted(src.tool.unique())]
    hs = np.empty(len(src)); bounds=[]
    for ii, hh in zip(rows, groups):
        order = ii[np.argsort(src.run.to_numpy()[ii],kind='stable')]
        hs[order] = hh
        bounds.append([(src.stage_code.to_numpy()[ii]<k).mean() for k in (1,2)])
    return dict(hs=hs,ht=ht,src=np.array(bounds),source_rows=rows)


def robust_weights(records, keys):
    risks=[]
    for key in keys:
        err=np.stack([abs(item['options'][key]-item['truth_bounds']) for item in records])
        risks.append(.5*err.mean(0)+.5*err.max(0))
    risks=np.stack(risks)
    pi=np.array([FAMILY_PRIOR[k[0]] for k in keys])[:,None]
    w=pi*np.exp(-(risks-risks.min(0))/.025)
    return w/w.sum(0),risks


def estimate_bounds(options,keys,weights):
    lo,hi=np.sum(np.stack([options[k] for k in keys])*weights,axis=0)
    if hi-lo<40/315:
        center=(hi+lo)/2;lo,hi=center-20/315,center+20/315
    return np.array([lo,hi])


def stage_prior(h, bounds):
    lo,hi=bounds
    return np.column_stack([np.tanh((lo-h)/.04), np.tanh(((lo+hi)/2-h)/.05), np.tanh((hi-h)/.04)])


def projected(mu, tensor, src, te, ref, bounds, keys, rank, cfg, amount):
    tr=src.signal_row.to_numpy();y=src.stage_code.to_numpy();d=src.tool.to_numpy()
    f=coordinates(mu,tensor,tr,te,y,d,rank,amount)
    a,b,_=shared(f,y,d)
    _,p=teacher(a,b,y,d,keys,cfg['weight'])
    p=screen(p,ref['ht'],bounds)
    x,v,drift=shared(f,y,d,p)
    x=transport(x,v,ref,bounds,1.)
    return x,v,dict(screened=len(p[0]),drift=drift)


def pseudo(h,bounds):
    label=np.digitize(h,bounds)
    distance=np.min(abs(h[:,None]-bounds),axis=1)
    idx=np.flatnonzero(distance>.04)
    weights=np.minimum((distance[idx]-.04)/.05,1.)
    return idx,label[idx],weights


def svm_margins(x,v,y,keys,cfg,h,bounds,fake=None):
    # Pseudo-labels are real target signal coordinates, retained identically for all arms.
    ids,c,confidence=pseudo(h,bounds)
    a,labels,wt=x,y,np.ones(len(y))
    original=x
    if fake is not None:
        anchor,core=fake
        a=np.vstack((x,np.column_stack((anchor[:,:3],core))))
        original=np.vstack((x,anchor))
        labels=four.boundary.late_y(y,len(anchor));wt=np.ones(len(labels))
    a=np.vstack((a,v[ids])); original=np.vstack((original,v[ids]))
    labels=np.r_[labels,c];wt=np.r_[wt,confidence]
    decision=margins(a,v,labels,wt,keys)
    scale=decision.scale
    if fake is not None:
        scale=margins(original,v,labels,wt,keys).scale
    return exp.fuse(decision.raw/scale,cfg['weight'])


def classify(raw,h,bounds,beta):
    return four.votes(raw+beta*stage_prior(h,bounds)).argmax(1)


def run(held):
    root=HERE/'structured'/f'C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held)
    flutes=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True)
    src=pd.concat((src,flutes),axis=1)
    mu,legacy,waves=arrays()
    orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3]
    tooth=np.load(HERE/'features/teeth.npy',mmap_mode='r');t=np.load(HERE/'features/tensor.npy',mmap_mode='r')
    features=ce.views(mu,orders,tooth,t)
    first=ce.OLD/f'revised/force/C{held}/lock.json'
    previous=json.loads(first.read_text(encoding='utf8'))['choice']
    tensor={'legacy':legacy,'orders':orders}[previous['view']]
    paths=[Path(__file__),Path(ce.__file__),HERE/'features/ready.json',first,ce.OLD/'transfer_fix.py',ce.OLD/'common_phm.py',PREVIOUS/f'results/C{held}/plan.npz']
    signature={str(p.relative_to(HERE.parent)):prior.sha(p) for p in paths}
    if (root/'receipt.json').exists():
        saved=json.loads((root/'receipt.json').read_text(encoding='utf8'))
        if saved['signature']==signature and all(prior.sha(root/k)==v for k,v in saved['outputs'].items()):
            print('Verified existing complete fold',held,flush=True);return
        raise RuntimeError('Use a new version directory for a revised fit')
    def anonymous(ids):return ids[exp.old.anonymous_order(mu[ids],features['joint'][ids])]
    cv=[]
    for donor in np.unique(d):
        train=src[src.tool==donor];ev=src[src.tool!=donor].set_index('signal_row')
        test=anonymous(ev.index.to_numpy()); truth=ev.loc[test,'stage_code'].to_numpy()
        hs,opt=ce.estimate(*bundle(train,features,test))
        cv.append(dict(train=train,test=test,truth=truth,ref=reference(train,hs[:-1],hs[-1]),options=opt,
                       truth_bounds=np.array([(truth<k).mean() for k in (1,2)]),donor=int(donor)))
    opts=sorted(cv[0]['options']);w,risk=robust_weights(cv,opts)
    stats=[];calib=[]
    for r in cv:
        bounds=estimate_bounds(r['options'],opts,w)
        x,v,_=projected(mu,tensor,r['train'],r['test'],r['ref'],bounds,keys,rank,cfg,previous['normalize'])
        ht=r['ref']['ht'];raw=svm_margins(x,v,r['train'].stage_code.to_numpy(),keys,cfg,ht,bounds)
        scores=[]
        for beta in STRENGTH:
            m=metrics(r['truth'],classify(raw,ht,bounds,beta));scores.append(.6*m['acc']+.4*m['macro'])
        stats.append(scores)
        calib.append(dict(donor=r['donor'],bounds=bounds.tolist(),truth_bounds=r['truth_bounds'].tolist(),scores=scores))
    stats=np.stack(stats);quality=.6*stats.mean(0)+.4*stats.min(0)
    beta=STRENGTH[int(np.argmax(quality))]
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),settings=previous,rank=rank,svm=keys,
               stage_weight=beta,source_folds=calib,candidates=[dict(family=k[0],estimator=k[1],risk=r.tolist(),weight=s.tolist()) for k,r,s in zip(opts,risk,w)],signature=signature))
    print('Source calibration locked',held,calib,beta,flush=True)
    anon=anonymous(te);restore=np.argsort(anon);np.testing.assert_array_equal(anon[restore],te)
    hh,opt=ce.estimate(*bundle(src,features,anon));ref=reference(src,hh[:-1],hh[-1]);ht=ref['ht']
    bounds=estimate_bounds(opt,opts,w)
    x,v,trace=projected(mu,tensor,src,anon,ref,bounds,keys,rank,cfg,previous['normalize'])
    raw=svm_margins(x,v,y,keys,cfg,ht,bounds)
    out=dict(test=te,h=ht[restore],bounds=bounds,landmark=np.digitize(ht,bounds)[restore],
             full_real=classify(raw,ht,bounds,beta)[restore],svm_real=classify(raw,ht,bounds,0)[restore])
    prior.dump(root/'trace.json',dict(bounds=bounds.tolist(),curve_estimates={'/'.join(k):v.tolist() for k,v in opt.items()},**trace))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for key in ('left','right','donor','wear','wear_fraction','time_fraction'):
            np.testing.assert_array_equal(np.concatenate([draw[key] for draw in banks[1]]),plan[key])
    for seed in SEEDS:
        anchor,core,spec,step,logs=prior.head.train_source_generation(x,y,keys,*banks,seed)
        raw=svm_margins(x,v,y,keys,cfg,ht,bounds,(anchor,core))
        out['full_'+str(seed)]=classify(raw,ht,bounds,beta)[restore]
        out['svm_'+str(seed)]=classify(raw,ht,bounds,0)[restore]
        np.savez_compressed(root/f'features_{seed}.npz',anchor=anchor,core=core,spectrum=spec,step=step)
        prior.dump(root/f'train_{seed}.json',logs)
        print('Generated matched late pairs',held,seed,len(anchor),flush=True)
    np.savez_compressed(root/'pred.npz',**out)
    outs=['pred.npz','lock.json','trace.json',*[f'features_{s}.npz' for s in SEEDS],*[f'train_{s}.json' for s in SEEDS]]
    prior.dump(root/'receipt.json',dict(signature=signature,outputs={p:prior.sha(root/p) for p in outs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
