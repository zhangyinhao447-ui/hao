"""Use repeatability-weighted force increments to correct supported boundaries of the frozen classifier."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.optimize import nnls
import torch
from threadpoolctl import threadpool_limits
import revolution_metric as rm
import calibrate_decisions as old
from run_curve import HERE, ce, arrays, split, prior, exp, metrics, SEEDS
from ordinal import reference, sensor_summary


def load(path):return json.loads(path.read_text(encoding='utf8'))


def continuous(profiles):
    speeds=np.column_stack([z for z in profiles.values()]);speeds/=np.maximum(speeds.mean(0),1e-8)
    tt=np.cumsum(np.column_stack((speeds**.5,speeds,speeds**1.5)),axis=0);tt/=np.maximum(tt[-1],1e-8)
    Q=ce.geometry(len(tt))[0];return tt-Q@(Q.T@tt)


def soft_sensor(F,train,test,ref):
    src=[];labels=[]
    for ix in ref['source_rows']:
        g=train.iloc[ix];assert np.all(np.diff(g.run.to_numpy())>0)
        _,p=rm.estimates(F,g.signal_row.to_numpy(),ref['hs'][ix]);src.append(continuous(p))
        w=g.wear.to_numpy();q=ce.geometry(len(w))[0];labels.append((w-q@(q.T@w))/max(np.quantile(w,.98)-np.quantile(w,.02),1.))
    opts,p=rm.estimates(F,test,ref['ht']);tar=continuous(p);a=np.vstack(src);y=np.concatenate(labels)
    k=a.shape[1];reg=np.sqrt(len(a))*.045;w,_=nnls(np.vstack((a,reg*np.eye(k))),np.r_[y,np.full(k,reg/k)],maxiter=1000)
    opts['mix','amount','1']=ce.location(ce.projection((tar@w)[:,None]).ravel());opts['baseline','wear','1']=ref['proxy']
    return opts


def select(records,names):
    err=np.array([[abs(r['opt'][k]-r['truth_bound']) for k in names] for r in records]);risk=.5*(err.mean(0)+err.max(0))
    importance=np.array([4. if k[0] in ('mix','baseline') else 1. for k in names])[:,None]
    w=importance*np.exp(-(risk-risk.min(0))/.024);return w/w.sum(0)


def hypothesize(opts,names,w):
    return np.sum(np.stack([opts[k] for k in names])*w,axis=0)


def correct(p,h,b,err):
    # Keep the original prediction unless the independently estimated interval excludes
    # its boundary. Only flip an adjacent class within the disputed band of signal rank.
    cut=old.score_knots(h,np.eye(3)[p]);delta=b-cut
    new=cut+np.sign(delta)*np.maximum(abs(delta)-err,0.)
    if new[1]-new[0]<.12:return p.copy(),cut
    result=p.copy()
    for j in range(2):
        if cut[j]<new[j]:mask=(h>=cut[j])&(h<new[j])&(p==j+1);result[mask]=j
        if cut[j]>new[j]:mask=(h>=new[j])&(h<cut[j])&(p==j);result[mask]=j+1
    return result,new


def run(held):
    root=HERE/f'metric/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,_=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=sensor_summary(mu,orders)
    previous=ce.OLD/f'safe/force/C{held}';first=ce.OLD/f'revised/force/C{held}';choice=load(first/'lock.json')['choice'];tensor={'legacy':legacy,'orders':orders}[choice['view']]
    replay=HERE/f'ordinal_guard/C{held}';check=load(replay/'receipt.json');assert all(prior.sha(replay/k)==v for k,v in check['outputs'].items())
    files=[Path(__file__),Path(rm.__file__),Path(old.__file__),HERE/'features/cycle_scatter.json',replay/'receipt.json',previous/'receipt.json']
    signature={str(p.relative_to(HERE.parent)):prior.sha(p) for p in files}
    if (root/'receipt.json').exists():
        rec=load(root/'receipt.json');assert rec['signature']==signature and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    with np.load(HERE/'features/cycle_scatter.npz') as z:F={k:z[k] for k in z.files}
    cv=[]
    for donor in np.unique(d):
        train=src[src.tool==donor];target=src[src.tool!=donor].set_index('signal_row');idx=target.index.to_numpy();ii=idx[exp.old.anonymous_order(mu[idx],orders[idx,:,-1,-1])]
        truth=target.loc[ii,'stage_code'].to_numpy();x,v,ref,_,bias=old.primary(mu,tensor,orders,train.signal_row.to_numpy(),ii,train,keys,rank,cfg,choice)
        _,p=old.original(x,v,train.stage_code.to_numpy(),train.tool.to_numpy(),keys,cfg,bias);opt=soft_sensor(F,train,ii,ref)
        cv.append(dict(opt=opt,truth=truth,p=p,h=ref['ht'],truth_bound=np.array([(truth<j).mean() for j in (1,2)])))
    names=sorted(cv[0]['opt']);scores=[];tolerances=[]
    for j,r in enumerate(cv):
        other=cv[1-j];w=select([other],names);err=np.maximum(abs(hypothesize(other['opt'],names,w)-other['truth_bound']),.02)
        pp,b=correct(r['p'],r['h'],hypothesize(r['opt'],names,w),err);pair=[]
        for p in (r['p'],pp):
            m=metrics(r['truth'],p);pair.append((m['acc']+m['macro'])/2)
        scores.append(pair);tolerances.append(abs(hypothesize(r['opt'],names,w)-r['truth_bound']))
    scores=np.stack(scores);keep=bool(scores[:,1].mean()>=scores[:,0].mean() and np.min(scores[:,1]-scores[:,0])>=-1.)
    w=select(cv,names);tolerance=np.maximum(np.max(tolerances,axis=0),.02)
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),paired_source_cv=scores.tolist(),approved=keep,source_interval_radius=tolerance.tolist(),
               candidates=[dict(method='/'.join(k),weight=ww.tolist()) for k,ww in zip(names,w)],signature=signature));print('Paired source lock',held,keep,scores.round(2),flush=True)
    scrambled=np.random.default_rng(18347).permutation(te);ids=scrambled[exp.old.anonymous_order(mu[scrambled],ss[scrambled])];restore=np.argsort(ids)
    ref=reference(ss[tr],ss[ids],d,y,src.wear.to_numpy());opt=soft_sensor(F,src,ids,ref);b=hypothesize(opt,names,w);h=ref['ht'];out=dict(test=te,h=h[restore],bounds=b,landmark=np.digitize(h,b)[restore]);counts={}
    assert prior.sha(previous/'pred.npz')==load(previous/'receipt.json')['sha256']
    with np.load(previous/'pred.npz') as raw:
        np.testing.assert_array_equal(raw['test'],te);ix=np.searchsorted(te,ids)
        for s in ('real',*SEEDS):
            before=raw[f'full_{s}'][ix];pp,_=correct(before,h,b,tolerance);out[f'full_{s}']=(pp if keep else before)[restore];out[f'svm_{s}']=before[restore]
            out[f'proposal_{s}']=pp[restore];counts[str(s)]=int(np.sum(pp!=before))
    prior.dump(root/'trace.json',dict(bounds=b.tolist(),proposed_changes=counts,curve_estimates={'/'.join(k):z.tolist() for k,z in opt.items()},generated_inputs={str(s):prior.sha(replay/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(root/'pred.npz',**out);prior.dump(root/'receipt.json',dict(signature=signature,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1)
    with threadpool_limits(limits=1):run(a.held)
