"""Compare a pre-specified curve-shape registration to the first repair on source tools only."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score
from threadpoolctl import threadpool_limits
from common_phm import HERE,prior,split,exp,arrays,read_scores,generated
from ordinal import sensor_summary
from transfer_fix import coordinates,shared,teacher,screen,transport
from shape_bridge import derived

# The archived M2 tree also contains a module called run_fix.
module_spec=importlib.util.spec_from_file_location("phm_first_repair",HERE/"run_fix.py")
first_repair=importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(first_repair)
build_views,phase,STRENGTH=first_repair.build_views,first_repair.phase,first_repair.STRENGTH


def options(mu,tensor,order,tr,te,src,keys,rank,cfg,amount):
    ref=phase(mu,order,tr,te,src)
    ref=derived(sensor_summary(mu[tr],order[tr]),sensor_summary(mu[te],order[te]),src,ref)
    y,d=src.stage_code.to_numpy(),src.tool.to_numpy()
    f=coordinates(mu,tensor,tr,te,y,d,rank,amount)
    a,b,_=shared(f,y,d)
    _,joint=teacher(a,b,y,d,keys,cfg["weight"])
    for mode in ("elastic","curvature","combined"):
        bound=ref[mode]
        picks=screen(joint,ref["ht"],bound)
        a,b,drift=shared(f,y,d,picks)
        for strength in STRENGTH:
            yield mode,strength,transport(a,b,ref,bound,strength),b,dict(bounds=bound.tolist(),drift=drift,
                target_rows=te[picks[0]].tolist(),labels=picks[1].tolist(),conf=picks[2].tolist())


def calibrate(mu,tensor,order,src,keys,rank,cfg,amount):
    d=src.tool.to_numpy()
    rows=[]
    for donor in np.unique(d):
        tr,te=np.flatnonzero(d==donor),np.flatnonzero(d!=donor)
        te=te[exp.old.anonymous_order(mu[te],order[te,:,-1,-1])]
        source=src.iloc[tr]
        truth=src.stage_code.to_numpy()[te]
        for mode,strength,x,v,log in options(mu,tensor,order,tr,te,source,keys,rank,cfg,amount):
            p,_=read_scores(x,v,source.stage_code.to_numpy(),source.tool.to_numpy(),keys,cfg)
            acc,mf=100*accuracy_score(truth,p),100*f1_score(truth,p,labels=[0,1,2],average="macro")
            rows.append(dict(donor=int(donor),mode=mode,strength=strength,acc=acc,macro=mf,objective=(acc+mf)/2))
    return pd.DataFrame(rows)


def run(held,track):
    root=HERE/"shape_revision"/track/f"C{held}"
    root.mkdir(exist_ok=True,parents=True)
    previous=HERE/"revised"/track/f"C{held}"
    tr,te,src,y,d,keys,rank,cfg=split(held)
    mu,legacy,waves=arrays()
    orders=np.load(HERE/"features/orders.npy",mmap_mode="r")
    first=json.loads((previous/"lock.json").read_text(encoding="utf8"))["choice"]
    tensor=build_views(mu,legacy,orders)[first["view"]]
    order=orders[:,:3] if track=="force" else orders
    amount=first["normalize"]
    base=pd.read_csv(previous/"source_grid.csv")
    base=base[(base.view==first["view"])&(base.normalize==amount)&
              (base["mode"]==first["mode"])&(base.strength==first["strength"])]
    assert len(base)==2
    scores=calibrate(mu[tr],tensor[tr],order[tr],src,keys,rank,cfg,amount)
    scores.to_csv(root/"source_grid.csv",index=False)
    grid=scores.groupby(["mode","strength"],as_index=False).objective.agg(["mean","min"]).reset_index()
    candidates=grid[(grid["mean"]>base.objective.mean())&(grid["min"]>=base.objective.min()-1.)]
    winner=None if candidates.empty else candidates.sort_values(["mean","min"],ascending=False).iloc[0]
    method="retained" if winner is None else str(winner["mode"])
    strength=first["strength"] if winner is None else float(winner.strength)
    files=[previous/"lock.json",HERE/"shape_bridge.py",Path(__file__)]
    sig={p.name:prior.sha(p) for p in files}
    prior.dump(root/"selection.json",dict(method=method,strength=strength,view=first["view"],first=first,
        signature=sig,original_cv=float(base.objective.mean()),selected_cv=float(base.objective.mean() if winner is None else winner["mean"])))
    print(f"C{held} {track} second source lock {method} {strength}",flush=True)
    if winner is None:
        return
    te_anon=te[exp.old.anonymous_order(mu[te],order[te,:,-1,-1])]
    for mode,val,x,v,trace in options(mu,tensor,order,tr,te_anon,src,keys,rank,cfg,amount):
        if mode==method and val==strength:
            pred,guard=read_scores(x,v,y,d,keys,cfg)
            sp=prior.source_coordinates(src,waves)
            out=generated(x,v,src,held,keys,cfg,sp,guard,root,"full")
            out["full_real"]=pred
            restore=np.argsort(te_anon)
            np.savez_compressed(root/"pred.npz",test=te,**{k:a[restore] for k,a in out.items()})
            prior.dump(root/"trace.json",trace)
            return
    raise RuntimeError("Selected setting missing")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("held",choices=prior.TOOLS,type=int)
    parser.add_argument("track",choices=("force","seven"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(args.held,args.track)
