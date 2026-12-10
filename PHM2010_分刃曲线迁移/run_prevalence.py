"""Independent class-mixture calibration on labelled source bags; test cutter is one unlabelled bag."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import run_curve as base
import prevalence as mix
from run_curve import HERE,ce,PREVIOUS,split,arrays,prior,exp,four,metrics,SEEDS
from ordinal import reference,sensor_summary
from transfer_fix import coordinates,shared


def learn(records,names):
    maps={};error=[]
    for key in names:
        x=np.vstack([r['opts'][key] for r in records]);y=np.vstack([r['known'] for r in records]);mid=x.mean(0);ym=y.mean(0);xc=x-mid
        penalty=.035*len(x)*np.eye(2);A=np.linalg.solve(xc.T@xc+penalty,xc.T@(y-ym)+penalty)
        bias=ym-mid@A;maps[key]=(A,bias)
        e=[]
        for r in records:
            z=abs(r['opts'][key]@A+bias-r['known']);e.append(.4*z[0]+.6*z[1:].mean(0))
        error.append(.5*(np.max(e,axis=0)+np.mean(e,axis=0)))
    risk=np.stack(error);w=np.exp(-(risk-risk.min(0))/.023);return maps,w/w.sum(0),risk


def infer(opts,names,maps,w):
    return mix.stable(np.sum(np.stack([opts[k][0]@maps[k][0]+maps[k][1] for k in names])*w,axis=0))


def run(held):
    root=HERE/f'prevalence/C{held}';root.mkdir(parents=True,exist_ok=True);tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,waves=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=sensor_summary(mu,orders)
    t=np.load(HERE/'features/teeth.npy');g=np.load(HERE/'features/geometry.npy');noise=np.load(HERE/'features/modulation.npy');first=ce.OLD/f'revised/force/C{held}';choice=json.loads((first/'lock.json').read_text(encoding='utf8'))['choice'];tensor={'legacy':legacy,'orders':orders}[choice['view']]
    files=[Path(__file__),Path(mix.__file__),Path(base.__file__),Path(ce.__file__),first/'lock.json',HERE/'features/ready.json',HERE/'features/geometry.json',HERE/'features/modulation.json'];sig={str(p.relative_to(HERE.parent)):prior.sha(p) for p in files}
    if (root/'receipt.json').exists():
        rec=json.loads((root/'receipt.json').read_text(encoding='utf8'));assert sig==rec['signature'] and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    def anon(ii):return ii[exp.old.anonymous_order(mu[ii],ss[ii])]
    features=dict(means=np.column_stack((mu,mu/np.maximum(np.linalg.norm(mu,axis=1,keepdims=True),1e-6))),orders=ss,
                  teeth=t.reshape(len(t),-1),geometry=g.mean(1),imbalance=((t-t.mean(1,keepdims=True))/np.maximum(abs(t).mean(1,keepdims=True),1e-6)).reshape(len(t),-1),modulation=noise.mean(1))
    def bags(train,ids,queries=None):
        ts=train.signal_row.to_numpy();ys=train.stage_code.to_numpy();ds=train.tool.to_numpy();ref=reference(ss[ts],ss[ids],ds,ys,train.wear.to_numpy());parts=ref['source_rows']
        f=coordinates(mu,tensor,ts,ids,ys,ds,rank,choice['normalize']);a,b,_=shared(f,ys,ds)
        xs=[{**{k:z[ts[i]] for k,z in features.items()},'core':a[i,3:]} for i in parts];tx={**{k:z[ids] for k,z in features.items()},'core':b[:,3:]}
        return ref,mix.hypotheses(xs,tx,[ys[i] for i in parts],[ref['hs'][i] for i in parts],queries)
    records=[]
    for d0 in np.unique(d):
        train=src[src.tool==d0];val=src[src.tool!=d0].set_index('signal_row');ii=anon(val.index.to_numpy());truth=val.loc[ii,'stage_code'].to_numpy();bag,q=mix.validation_bags(truth);ref,opt=bags(train,ii,bag)
        records.append(dict(train=train,ids=ii,truth=truth,ref=ref,opts=opt,known=q))
    names=sorted(records[0]['opts']);rows=[]
    def read(x,v,y0,r,b,extra=None):
        if extra is None:plain=exp.fuse(exp.readout(x,v,y0,keys),cfg['weight'])
        else:plain=four.votes(four.augmented_scores(x,v,y0,keys,cfg['weight'],*extra)[0])
        raw=base.svm_margins(x,v,y0,keys,cfg,r['ht'],b,extra);return [plain.argmax(1),*[base.classify(raw,r['ht'],b,beta) for beta in base.STRENGTH]]
    for j,r in enumerate(records):
        # Learn the prevalence calibrator on the opposite source-validation direction.
        maps,w,_=learn([records[1-j]],names);b=infer(r['opts'],names,maps,w);train=r['train'];ref=r['ref'];x,v,_=base.projected(mu,tensor,train,r['ids'],ref,b,keys,rank,cfg,choice['normalize']);q=[]
        for pred in read(x,v,train.stage_code.to_numpy(),ref,b):
            m=metrics(r['truth'],pred);q.append(m['acc'])
        rows.append(dict(donor=int(train.tool.iloc[0]),bounds=b.tolist(),true_source_bounds=r['known'][0].tolist(),scores=q))
    cv=np.stack([r['scores'] for r in rows]);ix=int(np.argmax((cv.mean(0)+cv.min(0))/2));maps,w,risk=learn(records,names)
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),cv=rows,readout=ix,rank=rank,keys=keys,config=cfg,source_bags_per_direction=61,
               calibrators=[dict(method='/'.join(k),A=maps[k][0].tolist(),offset=maps[k][1].tolist(),weight=ww.tolist(),risk=rr.tolist()) for k,ww,rr in zip(names,w,risk)],signature=sig));print('Prevalence locked',held,ix,cv[:,ix].round(2),flush=True)
    ids=anon(te);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te);ref,opt=bags(src,ids);b=infer(opt,names,maps,w);h=ref['ht'];x,v,trace=base.projected(mu,tensor,src,ids,ref,b,keys,rank,cfg,choice['normalize']);pred=read(x,v,y,ref,b)
    out=dict(test=te,h=h[restore],bounds=b,landmark=np.digitize(h,b)[restore],full_real=pred[ix][restore],svm_real=pred[0][restore]);prior.dump(root/'trace.json',dict(bounds=b.tolist(),curve_estimates={'/'.join(k):z[0].tolist() for k,z in opt.items()},**trace))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([g[k] for g in banks[1]]),plan[k])
    for seed in SEEDS:
        a,c,sp,st,log=prior.head.train_source_generation(x,y,keys,*banks,seed);pred=read(x,v,y,ref,b,(a,c));out[f'full_{seed}']=pred[ix][restore];out[f'svm_{seed}']=pred[0][restore];np.savez_compressed(root/f'features_{seed}.npz',anchor=a,core=c,spectrum=sp,step=st);prior.dump(root/f'train_{seed}.json',log);print('Matched late pairs',held,seed,len(c),flush=True)
    np.savez_compressed(root/'pred.npz',**out);outputs=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in SEEDS],*[f'train_{s}.json' for s in SEEDS]];prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);args=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(args.held)
