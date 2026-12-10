"""Select and fit continuous-wear calibration, with a source-validated incumbent safeguard."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import absolute_transfer as model
import run_curve as base
from run_curve import HERE, CACHE, PREVIOUS, ce, split, arrays, exp, prior, metrics


def load(p):return json.loads(p.read_text(encoding='utf8'))


def run(held):
    root=HERE/f'absolute/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held)
    z=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True)
    src=pd.concat((src,z),axis=1)
    mu,legacy,waves=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3]
    v=np.load(HERE/'features/teeth.npy');g=np.load(HERE/'features/geometry.npy');n=np.load(HERE/'features/modulation.npy')
    def flat(x):return np.column_stack((x.mean(1),x.reshape(len(x),-1)))
    feat=dict(orders=ce.sensor_summary(mu,orders),loads=np.column_stack((mu,flat(v),flat(g))),noise=np.column_stack((mu,flat(n))))
    def anon(ii):return ii[exp.old.anonymous_order(mu[ii],feat['loads'][ii])]
    first=ce.OLD/f'revised/force/C{held}';choice=load(first/'lock.json')['choice'];tensor={'legacy':legacy,'orders':orders}[choice['view']]
    def estimate(train,ids):
        hh,opts=model.estimate(*base.bundle(train,feat,ids))
        return base.reference(train,hh[:-1],hh[-1]),opts
    cv=[]
    for k in np.unique(d):
        train=src[src.tool==k];target=src[src.tool!=k].set_index('signal_row');ii=anon(target.index.to_numpy());truth=target.loc[ii,'stage_code'].to_numpy()
        ref,opts=estimate(train,ii);cv.append(dict(train=train,ids=ii,truth=truth,ref=ref,opts=opts))
    names=sorted(cv[0]['opts']);
    err=np.asarray([[abs(r['opts'][key]-np.array([(r['truth']<k).mean() for k in (1,2)])) for key in names] for r in cv])
    risk=.5*(err.mean(0)+err.max(0));w=np.exp(-(risk-risk.min(0))/.02);w/=w.sum(0)
    rows=[]
    for r in cv:
        train,ht=r['train'],r['ref']['ht'];bounds=base.estimate_bounds(r['opts'],names,w)
        x,v,_=base.projected(mu,tensor,train,r['ids'],r['ref'],bounds,keys,rank,cfg,choice['normalize'])
        marg=base.svm_margins(x,v,train.stage_code.to_numpy(),keys,cfg,ht,bounds);scores=[]
        for beta in base.STRENGTH:
            m=metrics(r['truth'],base.classify(marg,ht,bounds,beta));scores.append((m['acc']+m['macro'])/2)
        rows.append(dict(donor=int(train.tool.iloc[0]),bounds=bounds.tolist(),scores=scores))
    scores=np.stack([r['scores'] for r in rows]);risk_score=.5*scores.min(0)+.5*scores.mean(0)
    ix=int(np.argmax(risk_score));beta=base.STRENGTH[ix]
    grid=pd.read_csv(first/'source_grid.csv');match=grid[(grid['mode']==choice['mode'])&(grid['view']==choice['view'])&(grid['strength']==choice['strength'])&(grid['normalize']==choice['normalize'])].sort_values('donor')
    assert len(match)==2 and np.array_equal(match.donor,[r['donor'] for r in rows])
    incumbent=match.objective.to_numpy()
    # Keep the incumbent when the candidate fails to improve mean donor validation,
    # or reduces either transfer direction by over one point on that validation.
    selected='absolute' if scores[:,ix].mean()>incumbent.mean()+1 and min(scores[:,ix]-incumbent)>=-1 else 'previous'
    files=[Path(__file__),Path(model.__file__),Path(base.__file__),Path(ce.__file__),HERE/'features/modulation.json',HERE/'features/geometry.json',first/'lock.json',first/'source_grid.csv']
    sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in files}
    if (root/'receipt.json').exists():
        receipt=load(root/'receipt.json');assert receipt['signature']==sig and all(prior.sha(root/k)==v for k,v in receipt['outputs'].items());return
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),cv=rows,svm=keys,rank=rank,stage_weight=beta,incumbent_cv=incumbent.tolist(),selected=selected,physical=choice,
               weights=[dict(source='/'.join(k),risk=r.tolist(),weight=wt.tolist()) for k,r,wt in zip(names,risk,w)],signature=sig))
    print('Absolute measurement lock',held,selected,scores[:,ix].round(2),incumbent.round(2),flush=True)
    ii=anon(te);restore=np.argsort(ii);np.testing.assert_array_equal(ii[restore],te)
    ref,opts=estimate(src,ii);ht=ref['ht'];bound=base.estimate_bounds(opts,names,w)
    x,v,trace=base.projected(mu,tensor,src,ii,ref,bound,keys,rank,cfg,choice['normalize']);raw=base.svm_margins(x,v,y,keys,cfg,ht,bound)
    out=dict(test=te,h=ht[restore],bounds=bound,landmark=np.digitize(ht,bound)[restore],full_real=base.classify(raw,ht,bound,beta)[restore],svm_real=base.classify(raw,ht,bound,0.)[restore])
    prior.dump(root/'trace.json',dict(bounds=bound.tolist(),curve_estimates={'/'.join(k):p.tolist() for k,p in opts.items()},**trace))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([b[k] for b in banks[1]]),plan[k])
    for s in base.SEEDS:
        anchor,core,spec,step,log=prior.head.train_source_generation(x,y,keys,*banks,s)
        raw=base.svm_margins(x,v,y,keys,cfg,ht,bound,(anchor,core));out[f'full_{s}']=base.classify(raw,ht,bound,beta)[restore];out[f'svm_{s}']=base.classify(raw,ht,bound,0.)[restore]
        np.savez_compressed(root/f'features_{s}.npz',anchor=anchor,core=core,spectrum=spec,step=step)
        prior.dump(root/f'train_{s}.json',log);print('Matched late pairs',held,s,len(anchor),flush=True)
    np.savez_compressed(root/'pred.npz',**out);outputs=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in base.SEEDS],*[f'train_{s}.json' for s in base.SEEDS]]
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);args=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(args.held)
