"""A fixed, multi-task pulse calibration tested reciprocally before deployment."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import pulse_wear as pm
import run_curve as base
from run_curve import HERE, CACHE, PREVIOUS, ce, split, arrays, exp, prior, metrics
from ordinal import reference, ranks


def load(path):return json.loads(path.read_text(encoding='utf8'))


def run(held):
    root=HERE/f'pulse/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held)
    fl=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True);src=pd.concat((src,fl),axis=1)
    mu,legacy,waves=arrays();order=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=ce.sensor_summary(mu,order)
    pulses=np.load(HERE/'features/pulses.npy',mmap_mode='r');first=ce.OLD/f'revised/force/C{held}';choice=load(first/'lock.json')['choice']
    tensor={'legacy':legacy,'orders':order}[choice['view']]
    sigfiles=[Path(__file__),Path(pm.__file__),Path(base.__file__),Path(ce.__file__),first/'lock.json',HERE/'features/pulses.json']
    sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in sigfiles}
    if (root/'receipt.json').exists():
        rec=load(root/'receipt.json');assert sig==rec['signature'] and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    def anon(v):return v[exp.old.anonymous_order(mu[v],ss[v])]
    def fit(train,test):
        ii=train.signal_row.to_numpy();r=reference(ss[ii],ss[test],train.tool.to_numpy(),train.stage_code.to_numpy(),train.wear.to_numpy())
        groups=[g.sort_values('run') for _,g in train.groupby('tool',sort=True)];ht=r['ht']
        est,curves,net=pm.fit([pulses[g.signal_row.to_numpy()] for g in groups],pulses[test],
                              [g[['flute_1','flute_2','flute_3']].to_numpy() for g in groups],ht)
        knots=np.stack(list(est.values()));median=np.median(knots,axis=0);spread=np.median(abs(knots-median),axis=0)
        rho=float(np.corrcoef(ranks(curves['100'].mean(1)),ht)[0,1]);trust=np.clip(rho,0,1)**2*.04/(spread+.04)
        proposal=trust*median+(1.-trust)*r['proxy']
        return r,proposal,curves,net,dict(candidates={k:v.tolist() for k,v in est.items()},rank_correlation=rho,trust=trust.tolist())
    folds=[];errors=[]
    for k in np.unique(d):
        train=src[src.tool==k];test=src[src.tool!=k].set_index('signal_row');ids=anon(test.index.to_numpy());truth=test.loc[ids,'stage_code'].to_numpy()
        r,b,_,_,_=fit(train,ids);fraction=np.array([(truth<j).mean() for j in (1,2)]);errors.append(np.vstack((abs(r['proxy']-fraction),abs(b-fraction))))
        folds.append(dict(train=train,test=ids,r=r,b=b,truth=truth));print('Fitted source pulse transfer',held,int(k),flush=True)
    e=np.stack(errors);use=(e[:,1].mean(0)<e[:,0].mean(0))&np.all(e[:,1]-e[:,0]<.035,axis=0)
    def combine(ref,prop):
        v=np.where(use,prop,ref['proxy']);lo=np.clip(v[0],.065,.68);return np.array([lo,np.clip(v[1],lo+.12,.935)])
    rows=[]
    for f in folds:
        r=f['r'];b=combine(r,f['b']);train=f['train'];x,v,_=base.projected(mu,tensor,train,f['test'],r,b,keys,rank,cfg,choice['normalize'])
        raw=base.svm_margins(x,v,train.stage_code.to_numpy(),keys,cfg,r['ht'],b);q=[]
        for beta in base.STRENGTH:
            m=metrics(f['truth'],base.classify(raw,r['ht'],b,beta));q.append((m['acc']+m['macro'])/2)
        rows.append(dict(donor=int(train.tool.iloc[0]),bounds=b.tolist(),scores=q))
    v=np.stack([z['scores'] for z in rows]);ix=int(np.argmax(.5*v.min(0)+.5*v.mean(0)));beta=base.STRENGTH[ix]
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),cv=rows,source_proposal_errors=e.tolist(),use_new=use.tolist(),stage_weight=beta,rank=rank,keys=keys,signature=sig))
    print('Pulse calibration locked',held,use.tolist(),v[:,ix].round(2),flush=True)
    ids=anon(te);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te)
    r,p,curves,net,details=fit(src,ids);bound=combine(r,p);ht=r['ht']
    x,v,trace=base.projected(mu,tensor,src,ids,r,bound,keys,rank,cfg,choice['normalize']);raw=base.svm_margins(x,v,y,keys,cfg,ht,bound)
    out=dict(test=te,h=ht[restore],bounds=bound,landmark=np.digitize(ht,bound)[restore],full_real=base.classify(raw,ht,bound,beta)[restore],svm_real=base.classify(raw,ht,bound,0.)[restore],
             **{'flutes_um_'+k:100*z[restore] for k,z in curves.items()})
    torch.save(net,root/'soft_sensor.pt');prior.dump(root/'trace.json',dict(bounds=bound.tolist(),learned=p.tolist(),reference=r['proxy'].tolist(),**details,**trace))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([b[k] for b in banks[1]]),plan[k])
    for s in base.SEEDS:
        a,c,sp,step,log=prior.head.train_source_generation(x,y,keys,*banks,s);raw=base.svm_margins(x,v,y,keys,cfg,ht,bound,(a,c));out[f'full_{s}']=base.classify(raw,ht,bound,beta)[restore];out[f'svm_{s}']=base.classify(raw,ht,bound,0.)[restore]
        np.savez_compressed(root/f'features_{s}.npz',anchor=a,core=c,spectrum=sp,step=step);prior.dump(root/f'train_{s}.json',log);print('Matched late pairs',held,s,len(c),flush=True)
    np.savez_compressed(root/'pred.npz',**out);outputs=['lock.json','trace.json','pred.npz','soft_sensor.pt',*[f'features_{s}.npz' for s in base.SEEDS],*[f'train_{s}.json' for s in base.SEEDS]]
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held)
