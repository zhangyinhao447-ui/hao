"""Run outer predictions without reading held-out labels. Save each matched seed for offline scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from pair_readout import HERE,OUT,exp,gen,old,verified,margins,predict,votes,sample_weights,mean_offset,anchored_coordinates
from run_augmentation import fold_banks
from monotone import train


def train_fold(held):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    locked=json.loads((OUT/"locked.json").read_text(encoding="utf-8"))
    assert locked["protocol_hash"]==old.base.digest(OUT/"protocol.json")
    cfg=locked["folds"][str(held)]
    spec,keys,rank=exp.params(held)
    w,rule,power=cfg["w"],cfg["rule"],cfg["power"]
    meta,mu,tensors=exp.data(); process=np.load(old.HERE/"process_conditions.npy")
    bp=exp.OUT/f"baseline_T{held}.npz"
    bi=verified(bp)
    with np.load(bp) as z:
        tr,te,y=z["tr"],z["te"],z["source_y"]
        assert set(meta.tool.iloc[tr])==set(cfg["source_tools"]) and set(meta.tool.iloc[te])=={held}
        domain=meta.tool.to_numpy()[tr]
        f=exp.tensors_for_fold(mu,tensors,tr,te,y,domain,rank)
        state={f"{name}{j}":z[f"{name}{j}"] for j in (1,2,3) for name in "MU"}
        if cfg["fraction"]==1:
            sx,tv=z["source_x"],z["target_x"]
        else:
            sx,tv,_=anchored_coordinates(f,state,cfg["fraction"])
    adjustment=mean_offset(sx,tv,y,bi["shared"]["E"]["pseudo"])
    def shifted(x):
        a=x.copy()
        a[:,:3]+=cfg["shift"]*adjustment[y]
        return a
    x=shifted(sx)
    realw=sample_weights(y,domain,power)
    real=margins(x,tv,y,realw,keys)
    values=dict(te=te,tr=tr,source_y=y,source_x=x,target_x=tv,offset=adjustment,real_margin=real.raw,real_scale=real.scale,
                pred_real=predict(real,real,w,rule),pred_real_unprotected=votes(exp.fuse(real.raw/real.scale,w)).argmax(1))
    # A second real-only B with identical readout; "B_same_offset" also gets the same precomputed shift for attribution.
    xb,vb=f.baseline
    for arm,source in (("B_native",xb),("B_same_offset",shifted(xb))):
        b=margins(source,vb,y,realw,keys)
        values["pred_"+arm]=predict(b,b,w,rule)
    dx,dv,ds,_,_=exp.fit_shared(f,y,domain,keys,conditional=False)
    if cfg["fraction"]!=1:
        dx,dv,_=anchored_coordinates(f,ds,cfg["fraction"])
    d=margins(shifted(dx),dv,y,realw,keys)
    values["pred_D_same_offset"]=predict(d,d,w,rule)
    banks,draws=fold_banks(dict(tr=tr,source_y=y,source_x=x),meta,process,held)
    plan={k:np.concatenate([draw[k] for draw in draws]) for k in draws[0]}
    with np.load(exp.OUT/f"F_T{held}.npz") as prev:
        for k in ("left","right","time","wear","time_fraction","wear_fraction","donor","interval_id"):
            np.testing.assert_array_equal(prev[k],plan[k])
    values.update(plan)
    yy=np.r_[y,np.full(len(plan["donor"]),2,dtype=int)]
    weights=sample_weights(y,domain,power,plan["donor"])
    deps={p.name:old.base.digest(p) for p in (OUT/"locked.json",Path(__file__),HERE/"monotone.py",HERE/"pair_readout.py",Path(gen.__file__),Path(exp.__file__),bp)}
    def evaluate(fake):
        aug=margins(np.vstack((x,fake)),tv,yy,weights,keys,len(y))
        return predict(real,aug,w,rule),votes(exp.fuse(aug.raw/aug.scale,w)).argmax(1)
    def save(path,data,logs):
        old.save_arrays(path,data)
        old.write_json(path.with_suffix(".json"),dict(sha256=old.base.digest(path),dependencies=deps,logs=logs,config=cfg))
    for method in ("time","wear"):
        values["pred_"+method],_=evaluate(plan[method+"_x"])
    save(OUT/f"real_T{held}.npz",values,dict(banks=[b.details for b in banks]))
    for seed in gen.SEEDS:
        path=OUT/f"aug_T{held}_s{seed}.npz"
        if path.exists() and path.with_suffix(".json").exists() and verified(path)["dependencies"]==deps:
            print(f"T{held} seed {seed} verified",flush=True)
            continue
        out={"te":te,"tr":tr}
        logs={}
        for method in ("single","two","legacy","full"):
            sets=[]; logs[method]=[]
            for b,draw in zip(banks,draws):
                if method in ("single","two"):
                    samples,info=gen.generate(b,draw,seed,method=="two",0.)
                else:
                    samples,info=train(b,draw,seed,adaptive=method=="full")
                logs[method].append(dict(donor=b.tool,**info))
                sets.append(samples)
            fake=np.vstack(sets)
            p,plain=evaluate(fake)
            out["samples_"+method]=fake
            out["pred_"+method]=p
            if method=="full":
                out["pred_full_unprotected"]=plain
                unrestricted=margins(np.vstack((x,fake)),tv,yy,np.r_[realw,np.ones(len(fake))],keys,len(y))
                out["pred_full_no_mass"]=predict(real,unrestricted,w,rule)
                out["pred_full_no_both"]=votes(exp.fuse(unrestricted.raw/unrestricted.scale,w)).argmax(1)
                heldout_late=np.flatnonzero(p==2)
                assert len(heldout_late)==len(np.unique(heldout_late))
            print(f"T{held} seed {seed} {method} done",flush=True)
        save(path,out,logs)
    print(f"T{held} all paired predictions saved",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("held",type=int,choices=(4,5,6))
    with threadpool_limits(limits=1):
        train_fold(parser.parse_args().held)
