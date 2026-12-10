"""Learn shared factors with source wear supervision, and fit a three-phase emission model."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import stage_tensor as st
import run_curve as base
from run_curve import HERE, CACHE, PREVIOUS, ce, split, arrays, exp, prior, metrics, four
from ordinal import reference
from transfer_fix import coordinates, transport


def load(path):return json.loads(path.read_text(encoding='utf8'))


def experiment(held):
    root=HERE/f'emissions/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held)
    z=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True)
    src=pd.concat((src,z),axis=1)
    mu,legacy,waves=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];summary=ce.sensor_summary(mu,orders)
    noise=np.load(HERE/'features/modulation.npy').mean(1);force=np.load(HERE/'features/geometry.npy').mean(1)
    first=ce.OLD/f'revised/force/C{held}';choice=load(first/'lock.json')['choice'];tensor={'legacy':legacy,'orders':orders}[choice['view']]
    def anon(ids):return ids[exp.old.anonymous_order(mu[ids],summary[ids])]
    def transform(train,test):
        ids=train.signal_row.to_numpy();y0=train.stage_code.to_numpy();dom=train.tool.to_numpy()
        ref=reference(summary[ids],summary[test],dom,y0,train.wear.to_numpy())
        f=coordinates(mu,tensor,ids,test,y0,dom,rank,choice['normalize']);x,v,drift=st.coordinates(f,train)
        ii=ref['source_rows'];hs,ht=[ref['hs'][i] for i in ii],ref['ht'];ys=[y0[i] for i in ii]
        opts={('legacy','wear'):ref['proxy']}
        for key,s,t in [('core',x[:,3:],v[:,3:]),('means',x[:,:3],v[:,:3]),('geometry',force[ids],force[test]),('modulation',noise[ids],noise[test])]:
            a=[s[i] for i in ii]
            for name,val in st.template_bounds(a,t,hs,ht,ys).items():opts[key,name]=val
            if key in ('core','modulation','geometry'):opts[key,'dispersion']=st.noise_breaks(a,t,hs,ht,ys)
        return x,v,opts,ref,drift
    cv=[]
    for donor in np.unique(d):
        train=src[src.tool==donor];val=src[src.tool!=donor].set_index('signal_row');test=anon(val.index.to_numpy());truth=val.loc[test,'stage_code'].to_numpy()
        x,v,opt,ref,_=transform(train,test);cv.append(dict(train=train,truth=truth,x=x,v=v,opt=opt,ref=ref))
    names=sorted(cv[0]['opt']);err=np.array([[abs(r['opt'][k]-np.array([(r['truth']<j).mean() for j in (1,2)])) for k in names] for r in cv]);risk=.5*(err.mean(0)+err.max(0));w=np.exp(-(risk-risk.min(0))/.025);w/=w.sum(0)
    # The two choices share the same projected tensor and target registration. One uses only
    # source/augmented observations in the readout; the others add target pseudo-labels.
    def score_heads(x,v,ref,b,y0,seed_data=None):
        if seed_data is None:plain=exp.fuse(exp.readout(x,v,y0,keys),cfg['weight'])
        else:
            marg,_=four.augmented_scores(x,v,y0,keys,cfg['weight'],*seed_data);plain=four.votes(marg)
        marg=base.svm_margins(x,v,y0,keys,cfg,ref['ht'],b,seed_data)
        return [plain.argmax(1),*[base.classify(marg,ref['ht'],b,beta) for beta in base.STRENGTH]]
    rows=[]
    for r in cv:
        b=base.estimate_bounds(r['opt'],names,w);ref=r['ref'];x=transport(r['x'],r['v'],ref,b,1.)
        preds=score_heads(x,r['v'],ref,b,r['train'].stage_code.to_numpy());scores=[]
        for p in preds:
            m=metrics(r['truth'],p);scores.append((m['acc']+m['macro'])/2)
        rows.append(dict(donor=int(r['train'].tool.iloc[0]),scores=scores,bounds=b.tolist()))
    ss=np.stack([r['scores'] for r in rows]);ix=int(np.argmax((ss.mean(0)+ss.min(0))/2))
    files=[Path(__file__),Path(st.__file__),Path(base.__file__),Path(ce.__file__),HERE/'features/modulation.json',HERE/'features/geometry.json',first/'lock.json']
    sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in files}
    if (root/'receipt.json').exists():
        rec=load(root/'receipt.json');assert sig==rec['signature'] and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),cv=rows,readout=ix,rank=rank,keys=keys,config=cfg,
               candidates=[dict(method='/'.join(k),risk=r.tolist(),weight=wt.tolist()) for k,r,wt in zip(names,risk,w)],signature=sig))
    print('Supervised Tucker and emission model locked',held,ix,ss[:,ix].round(2),flush=True)
    ii=anon(te);restore=np.argsort(ii);np.testing.assert_array_equal(ii[restore],te)
    ux,v,opt,ref,drift=transform(src,ii);b=base.estimate_bounds(opt,names,w);x=transport(ux,v,ref,b,1.)
    pred=score_heads(x,v,ref,b,y);ht=ref['ht'];out=dict(test=te,h=ht[restore],bounds=b,landmark=np.digitize(ht,b)[restore],
        full_real=pred[ix][restore],svm_real=pred[0][restore],before=exp.fuse(exp.readout(ux,v,y,keys),cfg['weight']).argmax(1)[restore])
    prior.dump(root/'trace.json',dict(bounds=b.tolist(),curve_estimates={'/'.join(k):v.tolist() for k,v in opt.items()},drift=drift))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([g[k] for g in banks[1]]),plan[k])
    for seed in base.SEEDS:
        a,c,s,p,log=prior.head.train_source_generation(x,y,keys,*banks,seed);pred=score_heads(x,v,ref,b,y,(a,c));out[f'full_{seed}']=pred[ix][restore];out[f'svm_{seed}']=pred[0][restore]
        np.savez_compressed(root/f'features_{seed}.npz',anchor=a,core=c,spectrum=s,step=p);prior.dump(root/f'train_{seed}.json',log);print('Matched late pairs',held,seed,len(c),flush=True)
    np.savez_compressed(root/'pred.npz',**out);outputs=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in base.SEEDS],*[f'train_{s}.json' for s in base.SEEDS]]
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);args=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):experiment(args.held)
