"""Five within-cut force observations for unlabeled landmark estimation; classifier input stays fixed."""
import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import torch
from threadpoolctl import threadpool_limits
from common_phm import HERE,PREVIOUS,prior,CACHE,exp,four,split,arrays
from signal_features import descriptors,DATA
from ordinal import ranks,reference,score_knots,sensor_summary
from shape_bridge import derived
from transfer_fix import coordinates,shared,teacher,screen,transport,endpoints
from consensus import learn_reliability,landmarks_for_target,calibrate_margin
from safe_transfer import compression_floor

WIDE=HERE/"wide"
PERCENT=np.array([.20,.35,.50,.65,.80])


def sample(row):
    raw=(DATA/row.file).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row.sha256
    ends=np.flatnonzero(np.frombuffer(raw,dtype=np.uint8)==10)
    span=row.segment_hi_50k-row.segment_lo_50k
    starts=row.segment_lo_50k+(PERCENT*span).astype(int)-4096
    starts[2]=row.start_50k
    assert np.all(np.diff(starts)>8192) and starts[0]-128>=row.segment_lo_50k
    assert starts[-1]+8192+128<=row.segment_hi_50k
    cs=[];means=[];center=None
    for i,start in enumerate(starts):
        lo=start-128; hi=start+8192+128
        payload=raw[int(ends[lo-1])+1:int(ends[hi-1])+1]
        x=pd.read_csv(io.BytesIO(payload),header=None,usecols=[0,1,2],dtype=np.float64).to_numpy().T
        w=resample_poly(x,1,2,axis=-1,padtype="line")[:,64:4160].astype(np.float32)
        if i==2: center=w
        w=w.astype(float);mu=w.mean(-1)
        cs.append(descriptors((w-mu[:,None])[:,None,:])[:,0,:])
        means.append(mu)
    return starts,center,np.stack(means),np.stack(cs)


def prepare():
    WIDE.mkdir(exist_ok=True)
    signature=prior.sha(Path(__file__))
    ready=WIDE/"ready.json"
    if ready.exists():
        m=json.loads(ready.read_text(encoding="utf8"))
        if m["signature"]==signature and all(prior.sha(WIDE/k)==v for k,v in m["outputs"].items()):
            return
    df=pd.read_csv(CACHE/"cuts.csv",usecols=["file","start_50k","sha256","segment_lo_50k","segment_hi_50k"])
    original=np.load(CACHE/"waves.npy",mmap_mode="r");pos=[];summary=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j,(starts,center,mean,h) in enumerate(pool.map(sample,df.itertuples(index=False))):
            np.testing.assert_array_equal(center,original[j]);pos.append(starts)
            # Median descriptor across the five positions, plus upstream and downstream
            # descriptors averaged over two observed windows each. Each cut remains one row.
            obs=np.concatenate((np.median(h,axis=0),np.mean(h[:2],axis=0),np.mean(h[3:],axis=0)),axis=0)
            summary.append(sensor_summary(np.median(mean,axis=0)[None,:],obs[None,:,:,None])[0])
            if (j+1)%200==0:print(f"{j+1} five-window force cuts",flush=True)
    np.save(WIDE/"summary.npy",np.stack(summary))
    np.save(WIDE/"starts.npy",np.stack(pos))
    prior.dump(ready,dict(signature=signature,outputs={k:prior.sha(WIDE/k) for k in ("starts.npy","summary.npy")},
                         n_cuts=len(summary),positions=PERCENT.tolist(),fs=25000))


def run(held):
    root=WIDE/f"C{held}"
    root.mkdir(exist_ok=True,parents=True)
    tr,te,src,y,d,keys,rank,cfg=split(held)
    mu,legacy,waves=arrays();signals=np.load(WIDE/"summary.npy")
    choice=json.loads((HERE/f"revised/force/C{held}/lock.json").read_text(encoding="utf8"))["choice"]
    tensor=legacy if choice["view"]=="legacy" else np.load(HERE/"features/orders.npy",mmap_mode="r")[:,:3]
    amount=choice["normalize"]
    floor,widths,smallest=compression_floor(src)
    errors=learn_reliability(mu[tr],tensor[tr],signals[tr],src,keys,rank,cfg,amount)
    prior.dump(root/"source_lock.json",dict(sources=np.unique(d).tolist(),choice=choice,compression_floor=floor.tolist(),
                                            errors=errors.tolist(),code=prior.sha(Path(__file__))))
    anon=te[exp.old.anonymous_order(mu[te],signals[te])]
    ref=reference(signals[tr],signals[anon],d,y,src.wear.to_numpy())
    f=coordinates(mu,tensor,tr,anon,y,d,rank,amount)
    x,v,_=shared(f,y,d)
    logits,joint=teacher(x,v,y,d,keys,cfg["weight"])
    selected=choice["mode"];trust=np.ones(2)
    bias=np.zeros(3);targets=[];pseudo=[];b0=[];bounds=[]
    if selected!="anchor":
        bounds=endpoints(ref,logits,selected)
        b0=bounds.tolist()
        strength=choice["strength"]
        if np.any(np.diff(np.r_[0.,bounds,1.])<floor):
            ref=derived(signals[tr],signals[anon],src,ref)
            bounds,trust,_,_=landmarks_for_target(mu,tensor,signals,tr,anon,src,keys,rank,cfg,amount,errors,
                                                  score_knots(ref["ht"],logits))
            selected="anchor" if np.any(np.diff(np.r_[0.,bounds,1.])<floor) else "boundary_calibrated"
            strength=float(np.mean(trust))
        if selected!="anchor":
            picks=screen(joint,ref["ht"],bounds)
            x,v,_=shared(f,y,d,picks)
            x=transport(x,v,ref,bounds,strength)
            targets=anon[picks[0]].tolist();pseudo=picks[1].tolist()
    real=exp.fuse(exp.readout(x,v,y,keys),cfg["weight"])
    if selected=="boundary_calibrated":bias=calibrate_margin(real,ref["ht"],bounds,trust)
    nbr,_=four.local.fractions(x,v,y,d)
    guard=four.measured_side(real+bias,nbr,cfg);back=np.argsort(anon)
    out=dict(test=te,full_real=four.decision_pair(real+bias,guard)[1][back])
    prior.dump(root/"trace.json",dict(selected=selected,initial_bounds=b0,final_bounds=np.asarray(bounds).tolist(),
                 bias=bias.tolist(),target_rows=targets,labels=pseudo))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f"results/C{held}/plan.npz") as plan:
        for k in ("left","right","donor","wear_fraction","time_fraction"):
            np.testing.assert_array_equal(np.concatenate([v[k] for v in banks[1]]),plan[k])
    for seed in four.SEEDS:
        anchor,core,spectrum,step,logs=prior.head.train_source_generation(x,y,keys,*banks,seed)
        margin,_=four.augmented_scores(x,v,y,keys,cfg["weight"],anchor,core)
        out[f"full_{seed}"]=four.decision_pair(four.votes(margin)+bias,guard)[1][back]
        np.savez_compressed(root/f"seed_{seed}.npz",mu=anchor[:,:3],core=core,side=spectrum,step=step)
        prior.dump(root/f"seed_{seed}.json",logs)
        print(f"C{held} wide reference {selected} seed {seed}",flush=True)
    np.savez_compressed(root/"pred.npz",**out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("operation",choices=("prepare","1","4","6"))
    arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if arg.operation=="prepare":prepare()
        else:run(int(arg.operation))
