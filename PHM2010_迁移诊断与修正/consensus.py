"""Calibrate the two ordered boundaries separately by reciprocal real-source errors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from common_phm import HERE,PREVIOUS,prior,split,exp,four,arrays
from ordinal import sensor_summary,reference,score_knots
from shape_bridge import derived
from transfer_fix import coordinates,shared,teacher,screen,transport

KEYS=("score","prior","proxy","signature","elastic","curvature")


def hypotheses(mu,tensor,signals,tr,te,src,keys,rank,cfg,amount):
    y,d=src.stage_code.to_numpy(),src.tool.to_numpy()
    ref=reference(signals[tr],signals[te],d,y,src.wear.to_numpy())
    sub=derived(signals[tr],signals[te],src,ref)
    x,v=shared(coordinates(mu,tensor,tr,te,y,d,rank,amount),y,d)[:2]
    s=exp.fuse(exp.readout(x,v,y,keys),cfg["weight"])
    sub["score"]=score_knots(sub["ht"],s)
    return np.stack([sub[k] for k in KEYS]),sub


def learn_reliability(mu,tensor,signals,src,keys,rank,cfg,amount):
    dom=src.tool.to_numpy(); errors=[]
    for donor in np.unique(dom):
        tr,ev=np.flatnonzero(dom==donor),np.flatnonzero(dom!=donor)
        ev=ev[exp.old.anonymous_order(mu[ev],signals[ev])]
        candidate,_=hypotheses(mu,tensor,signals,tr,ev,src.iloc[tr],keys,rank,cfg,amount)
        true=np.array([np.mean(src.stage_code.to_numpy()[ev]<k) for k in (1,2)])
        errors.append(candidate-true)
    return np.stack(errors)


def landmarks_for_target(mu,tensor,signals,tr,te,src,keys,rank,cfg,amount,errors,measured):
    estimates=[]; dom=src.tool.to_numpy()
    for donor in np.unique(dom):
        idx=np.flatnonzero(dom==donor)
        val,_=hypotheses(mu,tensor,signals,tr[idx],te,src.iloc[idx],keys,rank,cfg,amount)
        estimates.append(val)
    values=np.stack(estimates)
    mae=np.mean(abs(errors),axis=0)
    bounds=[]; trusts=[]; methods=[]
    for j in range(2):
        # Use the best three different estimators for this boundary, selected on sources.
        ids=np.argsort(mae[:,j],kind="stable")[:3]
        raw=values[:,ids,j]
        weight=1/(.04+abs(errors[:,ids,j]))
        bias=.5*np.clip(errors[:,ids,j],-.12,.12)
        est=np.average(raw-bias,weights=weight)
        dispersion=np.average(abs(raw-np.average(raw,weights=weight)),weights=weight)
        uncertainty=dispersion+np.mean(mae[ids,j])
        trust=float(np.clip(.10/max(uncertainty,.01),.25,1.))
        bounds.append(trust*est+(1-trust)*measured[j])
        trusts.append(trust)
        methods.append([KEYS[i] for i in ids])
    lo=np.clip(bounds[0],.065,.65)
    hi=np.clip(bounds[1],lo+.12,.935)
    return np.array([lo,hi]),np.array(trusts),methods,values


def calibrate_margin(scores,h,bounds,trust):
    delta=[]
    for j,k in enumerate(bounds):
        gap=scores[:,j]-scores[:,j+1]
        def local(at):
            weight=np.exp(-.5*((h-at)/.04)**2)
            return float(weight@gap/max(weight.sum(),1e-12))
        is_ordered=local(k-.05)>local(k+.05)
        # Regularize offsets by the observed score scale. No assigned target class counts.
        limit=max(.1,float(np.quantile(abs(gap),.75)))
        delta.append(-.8*trust[j]*np.clip(local(k),-limit,limit) if is_ordered else 0.)
    bias=np.array([delta[0],0.,-delta[1]])
    return bias-bias.mean()


def run(held,track):
    root=HERE/"consensus"/track/f"C{held}"
    root.mkdir(exist_ok=True,parents=True)
    tr,te,src,y,d,keys,rank,cfg=split(held)
    mu,legacy,waves=arrays()
    orders=np.load(HERE/"features/orders.npy",mmap_mode="r")
    v1=HERE/"revised"/track/f"C{held}/lock.json"
    fixed=json.loads(v1.read_text(encoding="utf8"))["choice"]
    view=fixed["view"];amount=fixed["normalize"]
    sensor=orders[:,:3] if track=="force" else orders
    tensor={"legacy":legacy,"orders":orders[:,:3],"seven":orders}[view]
    summary=sensor_summary(mu,sensor)
    errors=learn_reliability(mu[tr],tensor[tr],summary[tr],src,keys,rank,cfg,amount)
    sig={p.name:prior.sha(p) for p in (Path(__file__),HERE/"shape_bridge.py",HERE/"ordinal.py",
                     HERE/"common_phm.py",HERE/"transfer_fix.py",v1)}
    prior.dump(root/"source_lock.json",dict(hypotheses=KEYS,sources=np.unique(d).tolist(),
         signed_cv_errors=errors.tolist(),signature=sig))
    anon=te[exp.old.anonymous_order(mu[te],summary[te])]
    restore=np.argsort(anon)
    ref=reference(summary[tr],summary[anon],d,y,src.wear.to_numpy())
    ref=derived(summary[tr],summary[anon],src,ref)
    f=coordinates(mu,tensor,tr,anon,y,d,rank,amount)
    x,v,_=shared(f,y,d)
    score,joint=teacher(x,v,y,d,keys,cfg["weight"])
    measured=score_knots(ref["ht"],score)
    bounds,trust,selected,est=landmarks_for_target(mu,tensor,summary,tr,anon,src,keys,rank,cfg,amount,errors,measured)
    picks=screen(joint,ref["ht"],bounds)
    x,v,drift=shared(f,y,d,picks)
    x=transport(x,v,ref,bounds,float(np.mean(trust)))
    real=exp.fuse(exp.readout(x,v,y,keys),cfg["weight"])
    nbr,_=four.local.fractions(x,v,y,d)
    bias=calibrate_margin(real,ref["ht"],bounds,trust)
    side=four.measured_side(real+bias,nbr,cfg)
    raw_side=four.measured_side(real,nbr,cfg)
    outputs=dict(test=te,full_real=four.decision_pair(real+bias,side)[1][restore],
                 pre_real=four.decision_pair(real,raw_side)[1][restore])
    prior.dump(root/"trace.json",dict(source_only_mae=abs(errors).mean(0).tolist(),selected=selected,
           per_donor_estimates=est.tolist(),measured=measured.tolist(),bounds=bounds.tolist(),trust=trust.tolist(),
           svm_bias=bias.tolist(),drift=drift,target_rows=anon[picks[0]].tolist(),labels=picks[1].tolist()))
    spectra=prior.source_coordinates(src,waves)
    banks=prior.banks_for(src,x,held,spectra)
    with np.load(PREVIOUS/f"results/C{held}/plan.npz") as plan:
        for k in ("left","right","donor","wear","wear_fraction","time_fraction"):
            np.testing.assert_array_equal(np.concatenate([a[k] for a in banks[1]]),plan[k])
    for seed in four.SEEDS:
        anchor,core,spec,step,logs=prior.head.train_source_generation(x,y,keys,*banks,seed)
        m,_=four.augmented_scores(x,v,y,keys,cfg["weight"],anchor,core)
        scores=four.votes(m)
        outputs[f"pre_{seed}"]=four.decision_pair(scores,raw_side)[1][restore]
        outputs[f"full_{seed}"]=four.decision_pair(scores+bias,side)[1][restore]
        np.savez_compressed(root/f"seed_{seed}.npz",means=anchor[:,:3],core=core,spectrum=spec,step=step)
        prior.dump(root/f"seed_{seed}.json",logs)
        print(f"C{held} {track} registered both boundaries, seed {seed}",flush=True)
    np.savez_compressed(root/"pred.npz",**outputs)
    prior.dump(root/"complete.json",dict(signature=sig,outputs={k:prior.sha(root/k) for k in
              ("pred.npz","source_lock.json","trace.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=prior.TOOLS)
    p.add_argument("track",choices=("force","seven"))
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held,args.track)
