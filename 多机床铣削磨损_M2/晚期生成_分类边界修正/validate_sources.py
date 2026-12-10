"""Choose a common late-stage decision rule by mutual validation on the two outer source tools."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from boundary import HERE, OUT, SEEDS, GRID, MarginSVM, decisions, fuse_margins, late_y, source_lock
from boundary import local, metadata, digest, previous_metrics
import late_generation as gen


def get_margins(x,v,y,keys,weight):
    heads=[MarginSVM(x[:,col],y,key) for col,key in zip((slice(None,3),slice(3,None)),keys)]
    m=[h.raw(v[:,col])/h.scale for h,col in zip(heads,(slice(None,3),slice(3,None)))]
    return fuse_margins(*m,weight)


def run(held):
    cfg=source_lock(held)
    meta,process=metadata()
    _,mu,tensor=local.exp.data()
    _,keys,rank=local.exp.params(held)
    source=cfg["sources"]
    assert set(source)=={4,5,6}-{held}
    logs=[]
    for donor,validation in (source,source[::-1]):
        tr=np.flatnonzero(meta.tool.to_numpy()==donor)
        ev=np.flatnonzero(meta.tool.to_numpy()==validation)
        y=meta.stage_code.to_numpy()[tr]
        tool=meta.tool.to_numpy()[tr]
        f=local.exp.tensors_for_fold(mu,tensor,tr,ev,y,tool,rank)
        x,v,_,_,_=local.exp.fit_shared(f,y,tool,keys,True)
        real=local.exp.readout(x,v,y,keys)
        early_side=local.reference_side(local.fuse_gap(real,cfg["weight"]),local.fractions(x,v,y,tool)[0],
                                        cfg["band"],cfg["quorum"])
        late=np.flatnonzero(y==2)
        bank=gen.LateBank(x[late],meta.iloc[tr[late]],process[tr[late]])
        draw=bank.draw(int(np.ceil(len(late)/2)),np.random.default_rng(51907+donor*97+validation))
        assert np.isin(draw["left"],tr).all() and np.isin(draw["right"],tr).all()
        margins=[("real",0,get_margins(x,v,y,keys,cfg["weight"]))]
        for seed in SEEDS:
            fake,_=gen.generate(bank,draw,seed,True,.5)
            m=get_margins(np.vstack((x,fake)),v,late_y(y,len(fake)),keys,cfg["weight"])
            margins.append(("reference_gan",seed,m))
        validation_truth=meta.stage_code.to_numpy()[ev]
        for training,seed,margin in margins:
            default=decisions(margin,early_side)
            base=previous_metrics.metrics(validation_truth,default)
            for mix,offset in GRID:
                pred=decisions(margin,early_side,mix,offset)
                result=previous_metrics.metrics(validation_truth,pred)
                logs.append(dict(outer=held,donor=donor,validate=validation,training=training,seed=seed,
                                 mix=mix,offset=offset,acc=result["acc"],macro=result["macro"],
                                 delta_acc=result["acc"]-base["acc"],delta_macro=result["macro"]-base["macro"],
                                 changed=int(np.sum(pred!=default))))
    frame=pd.DataFrame(logs)
    means=frame.groupby(["mix","offset","training","validate"])[["delta_acc","delta_macro"]].mean().reset_index()
    means["objective"]=(means.delta_acc+means.delta_macro)/2
    scores=means.groupby(["mix","offset"],as_index=False).agg(
        worst_acc=("delta_acc","min"),worst_macro=("delta_macro","min"),
        mean_gain=("objective","mean"),worst_gain=("objective","min"))
    eligible=scores[(scores.worst_acc>=-1e-10)&(scores.worst_macro>=-1e-10)].copy()
    eligible["abs_offset"]=eligible.offset.abs()
    selected=eligible.sort_values(["worst_gain","mean_gain","abs_offset","mix","offset"],
                                  ascending=[False,False,True,True,True]).iloc[0]
    path=OUT/f"source_validation_T{held}.csv"
    frame.to_csv(path,index=False,encoding="utf-8-sig",float_format="%.10g")
    info=dict(held=held,sources=source,mix=float(selected.mix),offset=float(selected.offset),
              mean_gain=float(selected.mean_gain),worst_gain=float(selected.worst_gain),
              feasible=int(len(eligible)),validation_sha256=digest(path),
              selection_sha256=digest(HERE/"validate_sources.py"),rule_sha256=digest(HERE/"boundary.py"))
    (OUT/f"source_lock_T{held}.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    print(f"T{held} source validation complete: mix={selected.mix}, offset={selected.offset}, mean gain={selected.mean_gain:.4f}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=(4,5,6))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(p.parse_args().held)
