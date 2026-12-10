"""Matched study: additional source sensors provide training supervision; both tests use force only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import run_curve as base
import source_supervision as student
from run_curve import HERE,PREVIOUS,CACHE,ce,arrays,prior,exp,four,split,metrics,SEEDS
from ordinal import reference,sensor_summary
from transfer_fix import coordinates,transport


def run(held,privileged):
    method='privileged' if privileged else 'force_control';root=HERE/method/f'C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);fl=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True);src=pd.concat((src,fl),axis=1)
    mu,legacy,waves=arrays();sensor=np.load(ce.OLD/'features/orders.npy',mmap_mode='r');order=sensor[:,:3];summary=sensor_summary(mu,order)
    # This is the only read of a vibration or AE value. It is explicitly confined to both labelled donors.
    extra=sensor[tr,3:].copy() if privileged else None
    first=ce.OLD/f'revised/force/C{held}';config=json.loads((first/'lock.json').read_text(encoding='utf8'))['choice'];tensor={'legacy':legacy,'orders':order}[config['view']]
    files=[Path(__file__),Path(student.__file__),Path(ce.__file__),Path(base.__file__),first/'lock.json',ce.OLD/'features/ready.json'];sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in files}
    if (root/'receipt.json').exists():
        rec=json.loads((root/'receipt.json').read_text(encoding='utf8'));assert sig==rec['signature'] and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    def anon(ii):return ii[exp.old.anonymous_order(mu[ii],summary[ii])]
    def encode(table,ev):
        idx=table.signal_row.to_numpy();inside=np.searchsorted(tr,idx);np.testing.assert_array_equal(tr[inside],idx)
        T,P=student.teacher(table,None if extra is None else extra[inside]);y0=table.stage_code.to_numpy();d0=table.tool.to_numpy();ref=reference(summary[idx],summary[ev],d0,y0,table.wear.to_numpy())
        f=coordinates(mu,tensor,idx,ev,y0,d0,rank,config['normalize']);x,v=student.projector(f,table,T,P);opts=student.estimates(x,v,table,T,P,ref)
        return x,v,ref,opts
    records=[]
    for tool in np.unique(d):
        train=src[src.tool==tool];val=src[src.tool!=tool].set_index('signal_row');i=anon(val.index.to_numpy());truth=val.loc[i,'stage_code'].to_numpy();x,v,r,opt=encode(train,i)
        records.append(dict(x=x,v=v,r=r,opt=opt,truth=truth,train=train))
    names=sorted(records[0]['opt']);err=np.array([[abs(z['opt'][k]-np.array([(z['truth']<j).mean() for j in (1,2)])) for k in names] for z in records]);risk=(err.mean(0)+err.max(0))/2;w=np.exp(-(risk-risk.min(0))/.04);w/=w.sum(0)
    def heads(x,v,y0,r,b,extra_pairs=None):
        if extra_pairs is None:plain=exp.fuse(exp.readout(x,v,y0,keys),cfg['weight'])
        else:plain=four.votes(four.augmented_scores(x,v,y0,keys,cfg['weight'],*extra_pairs)[0])
        m=base.svm_margins(x,v,y0,keys,cfg,r['ht'],b,extra_pairs)
        return [plain.argmax(1),*[base.classify(m,r['ht'],b,beta) for beta in base.STRENGTH]]
    cv=[]
    for z in records:
        r=z['r'];b=base.estimate_bounds(z['opt'],names,w);x=transport(z['x'],z['v'],r,b,1.);q=[]
        for p in heads(x,z['v'],z['train'].stage_code.to_numpy(),r,b):q.append(metrics(z['truth'],p)['acc'])
        cv.append(q)
    cv=np.array(cv);ix=int(np.argmax((cv.min(0)+cv.mean(0))/2));prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),source_extra_channels=4 if privileged else 0,target_extra_channels=0,
        extra_signal_rows=tr.tolist() if privileged else [],source_accuracy=cv.tolist(),readout=ix,rank=rank,keys=keys,candidates=[dict(method=k,risk=r.tolist(),weight=ww.tolist()) for k,r,ww in zip(names,risk,w)],signature=sig));print('Source channel study locked',held,method,ix,cv[:,ix].round(2),flush=True)
    i=anon(te);restore=np.argsort(i);np.testing.assert_array_equal(i[restore],te);x,v,r,opt=encode(src,i);b=base.estimate_bounds(opt,names,w);h=r['ht'];x=transport(x,v,r,b,1.);pr=heads(x,v,y,r,b)
    out=dict(test=te,h=h[restore],bounds=b,landmark=np.digitize(h,b)[restore],full_real=pr[ix][restore],svm_real=pr[0][restore]);prior.dump(root/'trace.json',dict(bounds=b.tolist(),curve_estimates={k:q.tolist() for k,q in opt.items()},source_extra_channels=4 if privileged else 0,target_extra_channels=0))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):np.testing.assert_array_equal(np.concatenate([g[k] for g in banks[1]]),plan[k])
    for seed in SEEDS:
        a,c,sp,st,log=prior.head.train_source_generation(x,y,keys,*banks,seed);pr=heads(x,v,y,r,b,(a,c));out[f'full_{seed}']=pr[ix][restore];out[f'svm_{seed}']=pr[0][restore]
        np.savez_compressed(root/f'features_{seed}.npz',anchor=a,core=c,spectrum=sp,step=st);prior.dump(root/f'train_{seed}.json',log);print('Matched',held,method,seed,len(c),flush=True)
    np.savez_compressed(root/'pred.npz',**out);outputs=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in SEEDS],*[f'train_{s}.json' for s in SEEDS]];prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        for privileged in (False,True):run(arg.held,privileged)
