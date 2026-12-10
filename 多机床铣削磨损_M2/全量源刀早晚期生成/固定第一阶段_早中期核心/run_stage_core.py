"""Paired full-source M2 study with original force outputs and early-core-only replacement."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_experiment as old
import early_core

OUT = HERE/"results"
SETTINGS = (("natural","uda"),("natural","source"),("balanced","uda"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol():
    prior = read(old.OUT/"protocol.json")
    assert prior["signature"]==sha256(json.dumps(old.protocol(),sort_keys=True).encode()).hexdigest()
    return dict(source_protocol=prior["signature"],primary="wear66/natural/uda",settings=SETTINGS,seeds=old.SEEDS,
                original_force="Lock all 540 original critic/generator training forwards and final inference forces per seed. Refit output SVMs with immutable force columns; require bitwise equality to original means and scores.",
                replacement="Only the 30 early synthetic core coordinates may change. Original late synthetic records are retained in full. Real files, quotas, interpolation endpoints, sample weights, UDA and fusion are frozen.",
                stage_loss="Opposite-source-tool RBF teacher with source-selected auxiliary C and gamma/30, balanced early/middle labels. Each early reference pairs to its own tool's nearest real middle cut in process and mean force. Match positive opposite-tool early-minus-middle margin, capped at 2, with Huber loss.",
                weight=early_core.GUIDE_WEIGHT,gap_cap=early_core.MAX_GAP,process_radius=old.gan.Q_MATCH,
                endpoints=["all-tool accuracy and Macro-F1","T5 real early-to-middle errors, corrected and introduced","core early/middle AUC and three-class threshold errors"],
                controls=["pure interpolation","original single","original two","frozen unguided replay","guided parallel with same original force for main and same late data","interpolation or single core with fixed original main"],
                steps=old.gan.STEPS,critics_per_step=old.gan.CRITICS,batch_per_minority=old.gan.PER_STAGE,
                code={p.name:old.base.digest(p) for p in (Path(__file__),Path(early_core.__file__))})


def train(held,sig):
    t0 = time.monotonic()
    path = OUT/f"T{held}.npz"
    audit_path = path.with_suffix(".json")
    if audit_path.exists() and path.exists():
        audit=read(audit_path)
        if audit["signature"]==sig and audit["sha256"]==old.base.digest(path):
            return f"T{held} verified"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original = old.OUT/f"T{held}_wear66.npz"
    audit = read(original.with_suffix(".json"))
    assert audit["arrays_sha256"]==old.base.digest(original)
    assert audit["signature"]==read(old.OUT/"protocol.json")["signature"]
    meta = pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(meta.signal_row,np.arange(len(meta)))
    tools = meta.tool.to_numpy()
    tr,te = np.flatnonzero(tools!=held),np.flatnonzero(tools==held)
    fit=meta.iloc[tr].reset_index(drop=True)
    y=fit.stage_code.to_numpy(int)
    spec=read(old.archive.OUT/"selected.json")[str(held)]
    assert len(tr)==1856 and len(te)==928 and spec["sources"]==sorted(fit.tool.unique())
    keys=tuple(tuple(cfg[1:3]) for cfg in (spec["mean_config"],spec["base_configs"][0]))
    q=np.load(old.HERE/"process_conditions.npy")
    x,v,weights=old.project(meta,tr,te,spec,"wear66",q)
    wear,_=old.gan.wear_coordinates(fit)
    bank=old.gan.SourceBank(x,fit,q[tr],wear)
    counts=[(np.count_nonzero(y==s)+1)//2 for s in old.gan.MINORITY]
    draw=old.fixed_draws(bank,counts,spec["sources"])["nonlinear"]
    fake_y=y[draw.ref]
    ids=tr[np.column_stack((draw.ref,draw.left,draw.right))]
    guide=early_core.StageGuide(bank,keys[1])
    saved=dict(tr=tr,te=te,ids=ids,fake_y=fake_y,fraction=draw.fraction)
    matched=np.flatnonzero(guide.middle>=0)
    saved.update(guide_reference=tr[matched],guide_middle=tr[guide.middle[matched]],
                 guide_target=guide.target_gap[matched].numpy())
    logs=[]
    with np.load(original) as prev:
        for name,val in (("tr",tr),("te",te),("source_y",y),("cell_weights",weights),("ids_nonlinear",ids),
                         ("fraction",draw.fraction),("fake_y",fake_y)):
            np.testing.assert_array_equal(val,prev[name])
        policies={}
        for policy in ("natural","balanced"):
            mass=weights if policy=="balanced" else np.ones(len(y))
            raw=old.score_heads(x,v,y,mass,keys)
            shift,_=old.adapt_real_only(x,v,y,mass,keys,raw)
            np.testing.assert_array_equal(shift,prev["shift_"+policy])
            added=np.array([mass[y==s].mean() for s in range(3)])[fake_y]
            np.testing.assert_array_equal(added,prev["fake_weights_"+policy])
            policies[policy]=(np.r_[mass,added],shift)
        labels=np.r_[y,fake_y]

        def score(arm,seed,fake,replicate=False):
            saved[f"x_{arm}_{seed}"]=fake
            if replicate:
                np.testing.assert_array_equal(fake,prev[f"x_{arm}_{seed}"])
            else:
                original_fake=prev[f"x_two_{seed}"]
                np.testing.assert_array_equal(fake[:,:3],original_fake[:,:3])
                np.testing.assert_array_equal(fake[fake_y==2],original_fake[fake_y==2])
            joined=np.vstack((x,fake))
            for policy,mode in SETTINGS:
                w,shift=policies[policy]
                xx=joined+shift[labels] if mode=="uda" else joined
                scores=old.score_heads(xx,v,labels,w,keys)
                key=f"s_{policy}_{mode}_{arm}_{seed}"
                assert scores.shape==(2,928,3) and np.isfinite(scores).all()
                if replicate:
                    np.testing.assert_array_equal(scores,prev[key])
                else:
                    np.testing.assert_array_equal(scores[0],prev[f"s_{policy}_{mode}_two_{seed}"][0])
                saved[key]=scores

        interp=bank.interpolate(draw)
        score("interp",0,interp,True)
        for seed in old.SEEDS:
            single,_=old.gan.generate(bank,"nonlinear","nonlinear",draw,seed,False)
            score("single",seed,single,True)
            base,history=early_core.fit(bank,draw,seed)
            score("two",seed,base,True)
            check,_=early_core.fit(bank,draw,seed,force_history=history)
            np.testing.assert_array_equal(check,base)
            for name,serial in (("parallel",False),("guided",True)):
                generated,_=early_core.fit(bank,draw,seed,force_history=history,guide=guide,serial=serial)
                generated[fake_y==2]=base[fake_y==2]
                score(name,seed,generated)
            for name,samples in (("interp",interp),("single",single),("two",base),("parallel",saved[f"x_parallel_{seed}"]),
                                 ("guided",saved[f"x_guided_{seed}"])):
                change=samples[fake_y==0,3:]-base[fake_y==0,3:]
                logs.append(dict(arm=name,seed=seed,early_core_rms=float(np.sqrt(np.mean(change**2))),
                                 **guide.assess(samples,draw)))
            print(f"T{held} seed {seed} verified ({time.monotonic()-t0:.0f}s)",flush=True)
    old.save_arrays(path,saved)
    old.write_json(audit_path,dict(signature=sig,sha256=old.base.digest(path),held=held,sources=spec["sources"],
                                   source_counts=np.bincount(y).tolist(),added=np.bincount(fake_y,minlength=3).tolist(),
                                   weight=spec["weight"],guide=guide.audit,diagnostics=logs,legacy_full_replay_exact=True,
                                   frozen_no_loss_exact=True,all_main_scores_exact=True,all_late_features_exact=True))
    return f"T{held} complete"


def one(held,sig):
    with threadpool_limits(limits=1):
        return train(held,sig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    doc=protocol()
    sig=sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()
    old.write_json(OUT/"protocol.json",dict(signature=sig,**doc))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job in as_completed([pool.submit(one,held,sig) for held in (4,5,6)]):
            print(job.result(),flush=True)


if __name__=="__main__":
    main()
