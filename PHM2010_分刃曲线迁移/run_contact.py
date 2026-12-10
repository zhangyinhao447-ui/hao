"""Source-selected contact-to-wear inversion inside the original two-branch late-GAN scheme."""
import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import curve_evidence as ce
import contact_transfer as inverse
import run_curve as base
from run_curve import HERE,PREVIOUS,arrays,split,exp,prior,SEEDS
from ordinal import reference,sensor_summary
from run_absolute import load


def run(held):
    root=HERE/f'contact/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,waves=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3]
    ss=sensor_summary(mu,orders);first=ce.OLD/f'revised/force/C{held}/lock.json';opt=load(first)['choice'];tensor={'legacy':legacy,'orders':orders}[opt['view']]
    evidence=HERE/'features/contact.json';assert prior.sha(HERE/'features/contact.npz')==load(evidence)['output']
    dependencies=(Path(__file__),Path(base.__file__),Path(inverse.__file__),evidence,first,PREVIOUS/f'results/C{held}/plan.npz')
    sig={str(p.relative_to(HERE.parent)):prior.sha(p) for p in dependencies}
    if (root/'receipt.json').is_file():
        r=load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    with np.load(HERE/'features/contact.npz') as f:data={k:f[k].astype(float) for k in f.files}
    def unordered(rows):
        rows=np.random.default_rng(187).permutation(rows)
        return rows[exp.old.anonymous_order(mu[rows],ss[rows])]
    def measure(table,target):
        idx=table.signal_row.to_numpy();ref=reference(ss[idx],ss[target],table.tool.to_numpy(),table.stage_code.to_numpy(),table.wear.to_numpy())
        options,curves=inverse.estimate(data,table,target,ref['ht']);return ref,options,curves
    cv=[]
    for donor in np.unique(d):
        train=src[src.tool==donor];test=src[src.tool!=donor].set_index('signal_row');ids=unordered(test.index.to_numpy());actual=test.loc[ids,'stage_code'].to_numpy()
        ref,suggestions,_=measure(train,ids)
        cv.append(dict(train=train,ids=ids,ref=ref,opt=suggestions,actual=actual,breaks=np.array([(actual<j).mean() for j in (1,2)])))
    names=sorted(cv[0]['opt'])
    def weights(rows):
        err=np.stack([[abs(r['opt'][k]-r['breaks']) for k in names] for r in rows]);risk=(err.mean(0)+err.max(0))/2
        w=np.exp(-(risk-risk.min(axis=0))/.045);return w/w.sum(0)
    quality=[];trace=[]
    for i,r in enumerate(cv):
        # Leave the current validation direction out of the model-family weighting.
        bounds=base.estimate_bounds(r['opt'],names,weights([cv[1-i]]));ref=r['ref'];train=r['train']
        x,v,_=base.projected(mu,tensor,train,r['ids'],ref,bounds,keys,rank,cfg,opt['normalize']);m=base.svm_margins(x,v,train.stage_code.to_numpy(),keys,cfg,ref['ht'],bounds)
        scores=[100*np.mean(r['actual']==base.classify(m,ref['ht'],bounds,beta)) for beta in base.STRENGTH];quality.append(scores)
        trace.append(dict(donor=int(train.tool.iloc[0]),estimates=bounds.tolist(),actual=r['breaks'].tolist(),accuracy=scores))
    quality=np.stack(quality);beta=base.STRENGTH[np.argmax(.5*quality.min(0)+.5*quality.mean(0))];w=weights(cv)
    prior.dump(root/'lock.json',dict(sources=sorted(set(d.tolist())),source_validation=trace,fusion=cfg['weight'],correction_strength=beta,rank=rank,keys=keys,signature=sig,
        weight={'/'.join(k):v.tolist() for k,v in zip(names,w)}));print('Locked contact fit',held,beta,quality.round(2).tolist(),flush=True)
    ids=unordered(te);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te)
    ref,suggestions,curves=measure(src,ids);b=base.estimate_bounds(suggestions,names,w);h=ref['ht'];x,v,traces=base.projected(mu,tensor,src,ids,ref,b,keys,rank,cfg,opt['normalize'])
    out=dict(test=te,h=h[restore],bounds=b,landmark=np.digitize(h,b)[restore]);order=np.argsort(h)
    for k,curve in curves.items():
        unordered_curve=np.empty_like(curve);unordered_curve[order]=curve;out['wear_'+'_'.join(k)]=unordered_curve[restore]
    def predict(seed,fake=None):
        margins=base.svm_margins(x,v,y,keys,cfg,h,b,fake)
        out[f'full_{seed}']=base.classify(margins,h,b,beta)[restore];out[f'svm_{seed}']=base.classify(margins,h,b,0.)[restore]
    predict('real');prior.dump(root/'trace.json',dict(bounds=b.tolist(),contact_estimates={'/'.join(k):a.tolist() for k,a in suggestions.items()},**traces))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for key in ('left','right','donor','wear','wear_fraction','time_fraction'):
            np.testing.assert_array_equal(np.concatenate([g[key] for g in banks[1]]),plan[key])
    for seed in SEEDS:
        anchor,core,spec,step,log=prior.head.train_source_generation(x,y,keys,*banks,seed);predict(seed,(anchor,core))
        np.savez_compressed(root/f'features_{seed}.npz',anchor=anchor,core=core,spectrum=spec,step=step);prior.dump(root/f'train_{seed}.json',log);print('Matched late features',held,seed,len(core),flush=True)
    np.savez_compressed(root/'pred.npz',**out);files=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in SEEDS],*[f'train_{s}.json' for s in SEEDS]]
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in files}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held)
