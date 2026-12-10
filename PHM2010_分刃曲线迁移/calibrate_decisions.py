"""Replay the incumbent and calibrate only its final ordinal decisions on reciprocal source data."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

import run_curve as base
from run_curve import ce, HERE, PREVIOUS, prior, arrays, split, exp, four, metrics
from ordinal import reference, sensor_summary, score_knots
from transfer_fix import coordinates,shared,teacher,screen,transport
from shape_bridge import derived
import consensus as co

spec=importlib.util.spec_from_file_location('archived_first_phm_registration',ce.OLD/'run_fix.py')
first=importlib.util.module_from_spec(spec);spec.loader.exec_module(first)


def load(p):return json.loads(p.read_text(encoding='utf8'))


def primary(mu,tensor,orders,tr,ids,src,keys,rank,cfg,choice,anchored=False):
    ref=first.phase(mu,orders,tr,ids,src);mode=choice['mode'];strength=choice['strength']
    for m,s,x,v,log in first.models(mu,tensor,tr,ids,src,keys,rank,cfg,choice['normalize'],ref, [] if anchored or mode=='anchor' else [mode]):
        if (anchored and m=='anchor') or (not anchored and m==mode and s==strength):
            bounds=np.array(log.get('bounds',ref['proxy']));return x,v,ref,bounds,np.zeros(3)
    raise ValueError('Source-locked archive alignment unavailable')


def backup(mu,tensor,orders,tr,ids,src,keys,rank,cfg,choice,errors):
    sig=sensor_summary(mu,orders);y=src.stage_code.to_numpy();d=src.tool.to_numpy();amt=choice['normalize']
    ref=reference(sig[tr],sig[ids],d,y,src.wear.to_numpy());ref=derived(sig[tr],sig[ids],src,ref)
    f=coordinates(mu,tensor,tr,ids,y,d,rank,amt);x,v,_=shared(f,y,d)
    sc,joint=teacher(x,v,y,d,keys,cfg['weight']);measured=score_knots(ref['ht'],sc)
    b,trust,*_=co.landmarks_for_target(mu,tensor,sig,tr,ids,src,keys,rank,cfg,amt,errors,measured)
    x,v,_=shared(f,y,d,screen(joint,ref['ht'],b));x=transport(x,v,ref,b,trust.mean())
    real=exp.fuse(exp.readout(x,v,y,keys),cfg['weight']);bias=co.calibrate_margin(real,ref['ht'],b,trust)
    return x,v,ref,b,bias


def original(x,v,y,d,keys,cfg,bias,extra=None):
    real=exp.fuse(exp.readout(x,v,y,keys),cfg['weight'])+bias
    nn,_=four.local.fractions(x,v,y,d);side=four.measured_side(real,nn,cfg)
    z=real if extra is None else four.votes(four.augmented_scores(x,v,y,keys,cfg['weight'],*extra)[0])+bias
    p=four.decision_pair(z,side)[1]
    return z,p


def evidence(s,p,h,b):
    gap=np.column_stack((s[:,0]-np.max(s[:,1:],axis=1),np.max(s[:,:2],axis=1)-s[:,2]))
    # Margins, the existing early/middle guard, and the independently fitted wear landmarks.
    hard=np.column_stack((2*(p<=0)-1,2*(p<=1)-1));phase=np.clip((b-h[:,None])/.09,-3,3)
    kernel=np.exp(-.5*((h[:,None]-h[None,:])/.03)**2);local=kernel@gap/kernel.sum(1,keepdims=True)
    return np.stack((gap,hard,local,phase),axis=-1)


def fit(recs,kind):
    good=[]
    for j in (0,1):
        x=np.concatenate([a['e'][:,j] for a in recs]);y=np.concatenate([a['truth']<=j for a in recs]).astype(float)
        cols=3 if kind=='margin' else 4;x=x[:,:cols]
        start=np.r_[0.,[1.,.4,.6,.25][:cols]]
        def loss(theta):
            logit=x@theta[1:]+theta[0];res=expit(logit)-y
            penalty=.02*np.sum((theta-start)**2)
            grad=np.r_[res.mean(),x.T@res/len(x)]+.04*(theta-start)
            return np.mean(np.logaddexp(0,logit)-y*logit)+penalty,grad
        out=minimize(loss,start,method='L-BFGS-B',jac=True,bounds=[(-1.5,1.5)]+[(0.,5.)]*cols)
        assert out.success;good.append(out.x)
    return good


def ordered(logit,h):
    # Likelihood for y<=0 and y<=1, under two ordered transitions. Search only signal rank.
    n=len(h);idx=np.argsort(h,kind='stable');u,counts=np.unique(h[idx],return_counts=True)
    loc=np.r_[0,np.cumsum(counts)];lo,hi=np.meshgrid(loc,loc,indexing='ij')
    allowed=(lo>=40-4)&(hi-lo>=40-4)&(hi<=n-(40-4));lo,hi=lo[allowed],hi[allowed]
    prefix=np.vstack((np.zeros(2),np.cumsum(logit[idx],axis=0)))
    k=np.argmax(prefix[lo,0]+prefix[hi,1]);ab=np.array([lo[k],hi[k]])
    b=np.array([(h[idx[j-1]]+h[idx[j]])/2 for j in ab]);return np.digitize(h,b),b


def apply(r,setting,model):
    if setting=='incumbent':return r['p'],score_knots(r['h'],np.eye(3)[r['p']])
    if setting=='order':return ordered(.5*r['e'][:,:,0]+.5*r['e'][:,:,1],r['h'])
    z=np.column_stack([r['e'][:,j,:len(c)-1]@c[1:]+c[0] for j,c in enumerate(model)]);return ordered(z,r['h'])


def run(held):
    root=HERE/f'ordinal_guard/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,waves=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3]
    sig=sensor_summary(mu,orders);initial=ce.OLD/f'revised/force/C{held}';old=ce.OLD/f'safe/force/C{held}';other=ce.OLD/f'consensus/force/C{held}'
    choice=load(initial/'lock.json')['choice'];route=load(old/'lock.json')['selected'];tensor={'legacy':legacy,'orders':orders}[choice['view']]
    paths=[Path(__file__),initial/'lock.json',old/'lock.json',old/'receipt.json',ce.OLD/'transfer_fix.py',ce.OLD/'ordinal.py',ce.OLD/'consensus.py',ce.OLD/'shape_bridge.py']
    signature={str(p.relative_to(HERE.parent)):prior.sha(p) for p in paths}
    if (root/'receipt.json').exists():
        rec=load(root/'receipt.json');assert rec['signature']==signature and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    def anon(ii,feature):return ii[exp.old.anonymous_order(mu[ii],feature[ii])]
    records=[]
    for donor in np.unique(d):
        train=src[src.tool==donor];val=src[src.tool!=donor].set_index('signal_row');i=anon(val.index.to_numpy(),orders[:,:,-1,-1]);truth=val.loc[i,'stage_code'].to_numpy()
        x,v,ref,b,bias=primary(mu,tensor,orders,train.signal_row.to_numpy(),i,train,keys,rank,cfg,choice)
        z,p=original(x,v,train.stage_code.to_numpy(),train.tool.to_numpy(),keys,cfg,bias);h=ref['ht']
        records.append(dict(e=evidence(z,p,h,b),p=p,h=h,truth=truth,donor=int(donor)))
    labels=['incumbent','order','margin','landmark'];cv=[]
    for j,r in enumerate(records):
        scal=[]
        for setting in labels:
            mdl=fit([records[1-j]],setting) if setting in ('margin','landmark') else None
            p,_=apply(r,setting,mdl);m=metrics(r['truth'],p);scal.append((m['acc']+m['macro'])/2)
        cv.append(scal)
    s=np.array(cv);utility=.5*s.mean(0)+.5*s.min(0);accepted=np.flatnonzero((s-s[:,[0]]).min(0)>=-1.)
    ix=accepted[np.argmax(utility[accepted])];setting=labels[ix];mdl=fit(records,setting) if setting in ('margin','landmark') else None
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),inner_donors=[r['donor'] for r in records],cv=s.tolist(),methods=labels,selected=setting,archive_route=route,
               coefficients=None if mdl is None else [a.tolist() for a in mdl],signature=signature));print('Final readout lock',held,setting,s[:,ix].round(2),flush=True)
    # Deliberately shuffle target rows before the standard feature-only canonicalization.
    shuffled=np.random.default_rng(77151).permutation(te)
    if route=='boundary_calibrated':
        ids=anon(shuffled,sig);err=np.asarray(load(other/'source_lock.json')['signed_cv_errors']);x,v,ref,b,bias=backup(mu,tensor,orders,tr,ids,src,keys,rank,cfg,choice,err)
    else:
        ids=anon(shuffled,orders[:,:,-1,-1]);x,v,ref,b,bias=primary(mu,tensor,orders,tr,ids,src,keys,rank,cfg,choice,route=='anchored')
    restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te);h=ref['ht']
    old_receipt=load(old/'receipt.json');assert prior.sha(old/'pred.npz')==old_receipt['sha256']
    with np.load(old/'pred.npz') as archive:baseline={k:archive[k] for k in archive.files}
    out=dict(test=te,h=h[restore]);replay=[];boundaries={}
    def finalize(key,extra=None):
        z,p=original(x,v,y,d,keys,cfg,bias,extra);np.testing.assert_array_equal(p[restore],baseline['full_'+key]);replay.append(key)
        r=dict(e=evidence(z,p,h,b),h=h,p=p);pred,cut=apply(r,setting,mdl);out['full_'+key]=pred[restore];out['svm_'+key]=p[restore];boundaries[key]=cut.tolist()
        if key=='real':out['bounds']=cut;out['landmark']=np.digitize(h,cut)[restore]
    finalize('real');banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([v[k] for v in banks[1]]),plan[k])
    for seed in base.SEEDS:
        a,c,sp,step,log=prior.head.train_source_generation(x,y,keys,*banks,seed);finalize(str(seed),(a,c));np.savez_compressed(root/f'features_{seed}.npz',anchor=a,core=c,spectrum=sp,step=step);prior.dump(root/f'train_{seed}.json',log);print('Archived predictions reproduced',held,seed,flush=True)
    prior.dump(root/'trace.json',dict(original_bounds=b.tolist(),bounds_by_seed=boundaries,matched_archive=replay,shuffled_target=True));np.savez_compressed(root/'pred.npz',**out)
    outputs=['lock.json','trace.json','pred.npz',*[f'features_{s}.npz' for s in base.SEEDS],*[f'train_{s}.json' for s in base.SEEDS]];prior.dump(root/'receipt.json',dict(signature=signature,outputs={k:prior.sha(root/k) for k in outputs}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held)
