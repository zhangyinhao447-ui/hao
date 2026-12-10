"""Calibrate early and late landmarks directly on physical sensor markers and window stability."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common_phm import HERE,PREVIOUS,prior,four,exp,split,arrays
from ordinal import reference,sensor_summary,landmarks,ranks,score_knots
from consensus import calibrate_margin
from transfer_fix import coordinates,shared,teacher,screen,transport


def marker_views(mu,a):
    kinds=[0,1,3,6,9,12,25,27,30,33,36,49,52,55,58,61,64]
    out=[];names=[]
    for pos in ("whole","alternating_A","alternating_B"):
        whole=a[:,:,:,7] if pos=="whole" else np.median(a[:,:,:,0:7:2] if pos.endswith("A") else a[:,:,:,1:7:2],axis=-1)
        log=whole[:,:,kinds].astype(float)
        # The last representation is a physical fractional amplitude referenced to RMS.
        absolutes=[0,1,2,3,4,5,11,12,13,14,15,16]
        mag=np.exp(np.clip(log[:,:,absolutes],-18,8))
        flat=np.concatenate((log,mag),axis=-1)
        out.append(np.column_stack((mu,np.sign(mu)*np.log1p(abs(mu)),flat.reshape(len(mu),-1))))
    n=a.shape[1]
    names=[f"mu{k}" for k in range(3)]+[f"signedlogmu{k}" for k in range(3)]
    names += [f"sensor{i+1}_{label}" for i in range(n) for label in
            ([f"log_or_ratio{v}" for v in kinds]+[f"amplitude{kinds[v]}" for v in absolutes])]
    return out,names


def evaluate_domains(h,views,truth_wear=None):
    seg=np.stack([landmarks(h,v) for v in views])
    level=None
    if truth_wear is not None:
        y=ranks(truth_wear)-.5
        r=ranks(views[0])-.5
        level=(y@r)/np.maximum(np.linalg.norm(y)*np.linalg.norm(r,axis=0),1e-8)
    return seg,level


def calibrate(source_markers,ref,src,names):
    knots=[];rho=[]
    for idx in ref["source_rows"]:
        k,r=evaluate_domains(ref["hs"][idx],[v[idx] for v in source_markers],src.wear.to_numpy()[idx])
        knots.append(k);rho.append(r)
    rho=np.stack(rho)
    valid=(np.min(abs(rho),axis=0)>.45)&(np.min(rho,axis=0)*np.max(rho,axis=0)>0)
    ks=np.stack(knots)
    err=ks-ref["src"][:,None,None,:]
    choice=[];diagnostic=[]
    for j in range(2):
        absolute=abs(err[:,:,:,j])
        domain_mean=absolute.mean(1)
        variation=np.max(np.ptp(ks[:,:,:,j],axis=1),axis=0)
        risk=domain_mean.mean(0)+.5*domain_mean.max(0)+.4*variation
        ranked=np.argsort(np.where(valid,risk,np.inf),kind="stable")
        # Use distinct physical families: at most one transform of each sensor/feature.
        unique=[];used=set()
        for z in ranked:
            if not valid[z]:
                break
            key=names[z].replace("signedlogmu","mu").replace("log_or_ratio","field").replace("amplitude","field")
            if key not in used:
                unique.append(int(z));used.add(key)
            if len(unique)==5:break
        if not unique:raise RuntimeError("No mutually monotone sensor marker")
        ids=np.asarray(unique,int)
        choice.append((ids,domain_mean[:,ids].mean(0)))
        diagnostic.append(dict(features=[names[jj] for jj in ids],source_error=domain_mean[:,ids].tolist()))
    return choice,diagnostic


def run(held,track):
    root=HERE/"marker"/track/f"C{held}"
    root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,waves=arrays()
    orders=np.load(HERE/"features/orders.npy",mmap_mode="r")
    lock=HERE/"revised"/track/f"C{held}/lock.json"
    config=json.loads(lock.read_text(encoding="utf8"))["choice"]
    tensor={"legacy":legacy,"orders":orders[:,:3],"seven":orders}[config["view"]]
    sensors=orders[:,:3] if track=="force" else orders
    features=sensor_summary(mu,sensors)
    anon=te[exp.old.anonymous_order(mu[te],features[te])]
    restore=np.argsort(anon)
    ref=reference(features[tr],features[anon],d,y,src.wear.to_numpy())
    sm,names=marker_views(mu[tr],sensors[tr])
    selected,diagnostic=calibrate(sm,ref,src,names)
    prior.dump(root/"source_lock.json",dict(sources=np.unique(d).tolist(),selected=diagnostic,
                 source_code=prior.sha(Path(__file__)),first_lock=prior.sha(lock)))
    tm,_=marker_views(mu[anon],sensors[anon]);zones,_=evaluate_domains(ref["ht"],tm)
    f=coordinates(mu,tensor,tr,anon,y,d,rank,config["normalize"])
    a,b,_=shared(f,y,d)
    s,joint=teacher(a,b,y,d,keys,cfg["weight"])
    estimated=score_knots(ref["ht"],s)
    bounds=[];trusts=[]
    for j,(ids,err) in enumerate(selected):
        pts=zones[:,ids,j].ravel()
        vals=np.median(pts)
        spread=np.median(abs(pts-vals))
        trust=np.clip(.06/(.01+spread+np.mean(err)),.25,1.)
        bounds.append(trust*vals+(1.-trust)*estimated[j]);trusts.append(trust)
    bounds[0]=np.clip(bounds[0],.065,.65)
    bounds=np.array([bounds[0],np.clip(bounds[1],bounds[0]+.12,.935)])
    picks=screen(joint,ref["ht"],bounds)
    x,v,drift=shared(f,y,d,picks)
    x=transport(x,v,ref,bounds,float(np.mean(trusts)))
    real=exp.fuse(exp.readout(x,v,y,keys),cfg["weight"])
    nbr,_=four.local.fractions(x,v,y,d)
    bias=calibrate_margin(real,ref["ht"],bounds,trusts)
    post=four.measured_side(real+bias,nbr,cfg);pre=four.measured_side(real,nbr,cfg)
    out=dict(test=te,full_real=four.decision_pair(real+bias,post)[1][restore],
             pre_real=four.decision_pair(real,pre)[1][restore])
    prior.dump(root/"trace.json",dict(bounds=bounds.tolist(),trust=trusts,measured=estimated.tolist(),
                 target_rows=anon[picks[0]].tolist(),labels=picks[1].tolist(),bias=bias.tolist(),drift=drift))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f"results/C{held}/plan.npz") as plan:
        for k in ("left","right","donor","wear_fraction","time_fraction"):
            np.testing.assert_array_equal(np.concatenate([a[k] for a in banks[1]]),plan[k])
    for seed in four.SEEDS:
        anchor,core,spectrum,step,logs=prior.head.train_source_generation(x,y,keys,*banks,seed)
        margin,_=four.augmented_scores(x,v,y,keys,cfg["weight"],anchor,core)
        ss=four.votes(margin)
        out[f"pre_{seed}"]=four.decision_pair(ss,pre)[1][restore]
        out[f"full_{seed}"]=four.decision_pair(ss+bias,post)[1][restore]
        np.savez_compressed(root/f"seed_{seed}.npz",mu=anchor[:,:3],core=core,spectrum=spectrum,step=step)
        prior.dump(root/f"seed_{seed}.json",logs)
        print(f"C{held} {track} marker seed {seed}",flush=True)
    np.savez_compressed(root/"pred.npz",**out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=prior.TOOLS);p.add_argument("track",choices=("force","seven"))
    arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held,arg.track)
