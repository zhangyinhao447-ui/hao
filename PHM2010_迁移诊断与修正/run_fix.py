"""Select the revision in reciprocal source validation, lock it, then fit without target labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score
from threadpoolctl import threadpool_limits

from common_phm import HERE,PREVIOUS,prior,exp,four,split,arrays,read_scores,generated
from ordinal import reference,sensor_summary
from transfer_fix import coordinates,shared,teacher,endpoints,screen,transport

NORM=(0.,.75)
MODES=("score","prior","wear","shape")
STRENGTH=(.5,1.)
VIEWS={"force":("legacy","orders"),"seven":("seven",)}


def build_views(mu,legacy,orders):
    return dict(legacy=legacy,orders=orders[:,:3],seven=orders)


def phase(mu,orders,tr,te,src):
    s=sensor_summary(mu[tr],orders[tr])
    t=sensor_summary(mu[te],orders[te])
    return reference(s,t,src.tool.to_numpy(),src.stage_code.to_numpy(),src.wear.to_numpy())


def models(mu,tensor,tr,te,src,keys,rank,cfg,amount,ref,modes=MODES):
    d=src.tool.to_numpy()
    y=src.stage_code.to_numpy()
    f=coordinates(mu,tensor,tr,te,y,d,rank,amount)
    a,b,drift=shared(f,y,d)
    logits,joint=teacher(a,b,y,d,keys,cfg["weight"])
    yield "anchor",0.,a,b,dict(drift=drift)
    for mode in modes:
        bound=endpoints(ref,logits,mode)
        picks=screen(joint,ref["ht"],bound)
        a2,b2,drift2=shared(f,y,d,picks)
        ids,classes,conf=picks
        log=dict(drift=drift2,bounds=bound.tolist(),source_landmarks=ref["src"].tolist(),
                 prechecked=int(len(joint[0])),ids=ids.tolist(),labels=classes.tolist(),confidence=conf.tolist())
        for strength in STRENGTH:
            yield mode,strength,transport(a2,b2,ref,bound,strength),b2,log


def select(mu,views,ordr,src,keys,rank,cfg,track):
    """All arrays in this function contain only the two labelled source cutters."""
    d=src.tool.to_numpy()
    donors=np.unique(d)
    rows=[]
    for donor in donors:
        tr=np.flatnonzero(d==donor)
        ev=np.flatnonzero(d!=donor)
        train=src.iloc[tr]
        te=ev[exp.old.anonymous_order(mu[ev],ordr[ev,:,-1,-1])]
        ref=phase(mu,ordr,tr,te,train)
        truth=src.stage_code.to_numpy()[te]
        for view in VIEWS[track]:
            tensor=views[view]
            for amount in NORM:
                for mode,strength,x,v,log in models(mu,tensor,tr,te,train,keys,rank,cfg,amount,ref):
                    pred,_=read_scores(x,v,train.stage_code.to_numpy(),train.tool.to_numpy(),keys,cfg)
                    acc=accuracy_score(truth,pred)*100
                    mf=f1_score(truth,pred,labels=[0,1,2],average="macro")*100
                    rows.append(dict(donor=int(donor),view=view,normalize=amount,mode=mode,strength=strength,
                                     acc=acc,macro=mf,objective=(acc+mf)/2))
    cols=["view","normalize","mode","strength"]
    frame=pd.DataFrame(rows)
    summary=frame.groupby(cols,sort=False).objective.agg(["mean","min"]).reset_index()
    best=summary.sort_values(["mean","min","strength"],ascending=[False,False,True],kind="stable").iloc[0]
    choice={k:(float(best[k]) if k in ("normalize","strength") else str(best[k])) for k in cols}
    return choice,frame


def run(held,track,only_lock):
    root=HERE/"revised"/track/f"C{held}"
    root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held)
    mu,legacy,waves=arrays()
    orders=np.load(HERE/"features/orders.npy",mmap_mode="r")
    views=build_views(mu,legacy,orders)
    features=orders[:,:3] if track=="force" else orders
    files=[Path(__file__),HERE/"transfer_fix.py",HERE/"ordinal.py",HERE/"common_phm.py",
           HERE/"features/ready.json",PREVIOUS/f"results/C{held}/fold.json"]
    signature={p.name:prior.sha(p) for p in files}
    lock_path=root/"lock.json"
    if lock_path.exists():
        saved=json.loads(lock_path.read_text(encoding="utf8"))
        if saved["signature"]!=signature:
            raise ValueError("Calibration does not match the code; version results in a fresh directory.")
        choice=saved["choice"]
    else:
        source_views={k:views[k][tr] for k in VIEWS[track]}
        choice,grid=select(mu[tr],source_views,features[tr],src,keys,rank,cfg,track)
        grid.to_csv(root/"source_grid.csv",index=False)
        prior.dump(lock_path,dict(signature=signature,choice=choice,sources=sorted(int(v) for v in np.unique(d)),
                   rank=rank,svm=keys,readout=cfg,track=track))
    print(f"C{held} {track} source lock {choice}",flush=True)
    if only_lock:
        return
    if (root/"complete.json").is_file():
        old=json.loads((root/"complete.json").read_text(encoding="utf8"))
        if old["signature"]==signature and all(prior.sha(root/k)==v for k,v in old["outputs"].items()):
            print("verified",flush=True)
            return
    shuffled=te[exp.old.anonymous_order(mu[te],features[te,:,-1,-1])]
    shuffled_order=np.argsort(shuffled)
    np.testing.assert_array_equal(shuffled[shuffled_order],te)
    tensor=views[choice["view"]]
    ref=phase(mu,features,tr,shuffled,src)
    outputs=dict(test=te)
    spectra=prior.source_coordinates(src,waves)
    def fit(name,x,v):
        pred,guard=read_scores(x,v,y,d,keys,cfg)
        outputs[name+"_real"]=pred[shuffled_order]
        draw=generated(x,v,src,held,keys,cfg,spectra,guard,root,name)
        for k,val in draw.items():
            outputs[k]=val[shuffled_order]
    native=coordinates(mu,tensor,tr,shuffled,y,d,rank,0.).baseline
    fit("native",*native)
    logs={}
    for mode,strength,x,v,log in models(mu,tensor,tr,shuffled,src,keys,rank,cfg,choice["normalize"],ref,
                             [] if choice["mode"]=="anchor" else [choice["mode"]]):
        if mode=="anchor":
            fit("anchored",x,v)
            if choice["mode"]=="anchor":
                for k,val in list(outputs.items()):
                    if k.startswith("anchored_"): outputs[k.replace("anchored_","full_")]=val
            logs["anchored"]=log
        elif mode==choice["mode"] and strength==choice["strength"]:
            fit("full",x,v)
            log["target_rows"]=shuffled[np.array(log["ids"],dtype=int)].tolist()
            logs["full"]=log
    prior.dump(root/"trace.json",logs)
    np.savez_compressed(root/"pred.npz",**outputs)
    prior.dump(root/"complete.json",dict(signature=signature,outputs={k:prior.sha(root/k) for k in
                   ("pred.npz","lock.json","source_grid.csv","trace.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=prior.TOOLS)
    p.add_argument("track",choices=VIEWS)
    p.add_argument("--lock-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held,args.track,args.lock_only)
