"""Use the six source flute histories as auxiliary measurements, grouped by physical cutter."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import flute_history as fh
import run_curve as base
from run_curve import HERE, CACHE, PREVIOUS, ce, split, arrays, exp, prior, metrics, four
from ordinal import reference


def load(path):return json.loads(path.read_text(encoding='utf8'))


def run(held):
    root=HERE/f'history/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);fl=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True);src=pd.concat((src,fl),axis=1)
    mu,legacy,waves=arrays();order=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=ce.sensor_summary(mu,order)
    pulses=np.load(HERE/'features/pulses.npy',mmap_mode='r');first=ce.OLD/f'revised/force/C{held}';choice=load(first/'lock.json')['choice'];tensor={'legacy':legacy,'orders':order}[choice['view']]
    def anon(ii):return ii[exp.old.anonymous_order(mu[ii],ss[ii])]
    def fit(train,ids):
        i=train.signal_row.to_numpy();r=reference(ss[i],ss[ids],train.tool.to_numpy(),train.stage_code.to_numpy(),train.wear.to_numpy());parts=r['source_rows']
        for k in parts:assert np.all(np.diff(train.run.to_numpy()[k])>0)
        groups=[pulses[i[k]] for k in parts];w=[train.iloc[k][['flute_1','flute_2','flute_3']].to_numpy() for k in parts]
        opts,perms=fh.estimate(groups,pulses[ids],[r['hs'][k] for k in parts],r['ht'],w);opts['reference','wear']=r['proxy'];return r,opts,perms
    files=[Path(__file__),Path(fh.__file__),Path(base.__file__),Path(ce.__file__),first/'lock.json',HERE/'features/pulses.json']
    sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in files}
    if (root/'receipt.json').exists():
        rec=load(root/'receipt.json');assert sig==rec['signature'] and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    folds=[]
    for k in np.unique(d):
        train=src[src.tool==k];test=src[src.tool!=k].set_index('signal_row');idv=anon(test.index.to_numpy());truth=test.loc[idv,'stage_code'].to_numpy();r,opts,_=fit(train,idv)
        folds.append(dict(train=train,ids=idv,truth=truth,r=r,opts=opts))
    names=sorted(folds[0]['opts']);err=np.array([[abs(f['opts'][k]-np.array([(f['truth']<j).mean() for j in (1,2)])) for k in names] for f in folds]);risk=.5*(err.mean(0)+err.max(0));weight=np.exp(-(risk-risk.min(0))/.025);weight/=weight.sum(0);rows=[]
    def predict(x,v,y0,r,b,extra=None):
        if extra is None:plain=exp.fuse(exp.readout(x,v,y0,keys),cfg['weight'])
        else:plain=four.votes(four.augmented_scores(x,v,y0,keys,cfg['weight'],*extra)[0])
        raw=base.svm_margins(x,v,y0,keys,cfg,r['ht'],b,extra);return [plain.argmax(1),*[base.classify(raw,r['ht'],b,val) for val in base.STRENGTH]]
    for f in folds:
        train,r=f['train'],f['r'];b=base.estimate_bounds(f['opts'],names,weight);x,v,_=base.projected(mu,tensor,train,f['ids'],r,b,keys,rank,cfg,choice['normalize']);q=[]
        for p in predict(x,v,train.stage_code.to_numpy(),r,b):
            m=metrics(f['truth'],p);q.append((m['acc']+m['macro'])/2)
        rows.append(dict(donor=int(train.tool.iloc[0]),bounds=b.tolist(),scores=q))
    v=np.stack([z['scores'] for z in rows]);ix=int(np.argmax(.5*v.min(0)+.5*v.mean(0)))
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),cv=rows,readout=ix,rank=rank,keys=keys,candidates=[dict(method='/'.join(k),risk=r.tolist(),weight=w.tolist()) for k,r,w in zip(names,risk,weight)],signature=sig));print('History method locked',held,ix,v[:,ix].round(2),flush=True)
    ids=anon(te);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te);r,opts,perms=fit(src,ids);b=base.estimate_bounds(opts,names,weight);ht=r['ht']
    x,v,trace=base.projected(mu,tensor,src,ids,r,b,keys,rank,cfg,choice['normalize']);pred=predict(x,v,y,r,b)
    out=dict(test=te,h=ht[restore],bounds=b,landmark=np.digitize(ht,b)[restore],full_real=pred[ix][restore],svm_real=pred[0][restore]);prior.dump(root/'trace.json',dict(bounds=b.tolist(),curve_estimates={'/'.join(k):z.tolist() for k,z in opts.items()},source_permutations=perms,**trace))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([z[k] for z in banks[1]]),plan[k])
    for s in base.SEEDS:
        a,c,sp,step,log=prior.head.train_source_generation(x,y,keys,*banks,s);pred=predict(x,v,y,r,b,(a,c));out[f'full_{s}']=pred[ix][restore];out[f'svm_{s}']=pred[0][restore]
        np.savez_compressed(root/f'features_{s}.npz',anchor=a,core=c,spectrum=sp,step=step);prior.dump(root/f'train_{s}.json',log);print('Matched late pairs',held,s,len(c),flush=True)
    np.savez_compressed(root/'pred.npz',**out);outputs=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in base.SEEDS],*[f'train_{s}.json' for s in base.SEEDS]];prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held)
