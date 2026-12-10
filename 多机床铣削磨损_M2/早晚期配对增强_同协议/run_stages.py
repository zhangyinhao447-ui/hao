"""Freeze a paired M2 protocol; compute predictions without target labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from stage_bank import HERE, FIX, OUT, exp, gen, old, verified, early_banks, budget_matched_indices

SEEDS = gen.SEEDS
BASE_FILE = old.PACKED / "per_tool_wear_stage_labels.csv"
PROCESS_FILE = old.HERE / "process_conditions.npy"
RULES = {
    "late": "archived late-only augmented late decision; measured early/middle reference",
    "strict": "joint early+late augmented late decision; same measured early/middle reference",
    "stage": "same joint late decision; early/middle reference fitted on real sources plus only early synthetics",
    "isolated": "archived late-only augmented late decision; early-augmented early/middle reference",
    "matched_strict": "fixed total budget, joint late decision; measured early/middle reference",
    "matched_stage": "same fixed total budget and late decision; early-augmented early/middle reference",
}


def previous_files(held):
    return {**{tag:exp.OUT/f"{prefix}_T{held}.npz" for tag,prefix in
               (("E","baseline"),("F","F"),("G","G"),("H","H"))},
            "boundary":FIX/"results"/f"boundary_T{held}.npz"}


def reference_checks(held):
    paths = previous_files(held)
    info = {key:verified(p) for key,p in paths.items()}
    hashes = {key:item["sha256"] for key,item in info.items()}
    assert info["boundary"]["rule"] == "real_gap"
    for key in ("E","F","G","H"):
        assert info["boundary"]["dependencies"][key] == hashes[key]
    return hashes


def inputs(held):
    paths = previous_files(held)
    with np.load(paths["E"]) as baseline:
        x, v, y = baseline["source_x"],baseline["target_x"],baseline["source_y"]
        tr, te, w = baseline["tr"],baseline["te"],float(baseline["w"])
        scores = baseline["scores_E"]
    assert len(tr)==1856 and len(te)==928 and not np.intersect1d(tr,te).size
    source = pd.read_csv(BASE_FILE).iloc[tr].copy()
    process = np.load(PROCESS_FILE)
    banks,draws = early_banks(x,tr,y,source,process,held)
    early_plan = {k:np.concatenate([d[k] for d in draws]) for k in draws[0]}
    with np.load(paths["F"]) as f:
        late_plan = {k:f[k] for k in ("left","right","donor","time","wear","time_fraction","wear_fraction")}
    for stage,plan in ((0,early_plan),(2,late_plan)):
        for k in ("left","right"):
            ids = plan[k]
            assert np.isin(ids,tr).all()
            endpoints = source.loc[ids]
            np.testing.assert_array_equal(endpoints.tool,plan["donor"])
            assert (endpoints.stage_code == stage).all()
    ne,nl = len(early_plan["donor"]),len(late_plan["donor"])
    assert ne == int(np.ceil((y==0).sum()/2)) and nl == int(np.ceil((y==2).sum()/2))
    keep = budget_matched_indices(late_plan["donor"],source,nl-ne)
    return x,v,y,tr,te,w,scores,banks,draws,early_plan,late_plan,keep


def prepare():
    OUT.mkdir(exist_ok=True)
    rules = dict(folds=[4,5,6],seeds=list(SEEDS),arms=["real","time","wear","single","two","mono"],
                 backbone="frozen real-only E including shared Tucker, stage centroids, old kernels and source-selected weights",
                 source_training="all labelled true source rows, unit SVM sample weights for real and synthetic alike",
                 early_curve="same nonnegative quadratic as late fitted separately within donor and stage; minutes since first observed cut",
                 bank="source donor only; process distance <=1.5; <=40 runs apart; >=5um fitted wear difference; internal real reference; time fraction .2 to .8",
                 augmentation="ceil(real count / 2) separately per minority stage; no middle synthesis; largest remainder by donor, stable ties",
                 secondary_budget="same total as original late-only; keep all new early, remove late proportionally from a frozen, randomly ordered draw",
                 model="same 180 generator steps, two critic updates per step, batch 32, noise width 8, WGAN-GP 10, ranking coefficient 0 or 0.5",
                 routing=RULES,metrics="seed mean within each tool, then equal tool mean; labels restricted to offline scoring",
                 files={},hashes={p.name:old.base.digest(p) for p in (Path(__file__), HERE/"stage_bank.py",Path(gen.__file__),
                         Path(exp.__file__),Path(gen.gan.__file__),Path(old.base.__file__),BASE_FILE,PROCESS_FILE)})
    for held in (4,5,6):
        hashes = reference_checks(held)
        _,_,_,tr,te,w,_,banks,draws,early,late,keep=inputs(held)
        observations=[]
        for b,d in zip(banks,draws):
            observations.append(dict(**b.details,synthetic=len(d["donor"]),draw_order=b.order_stats(d["wear_x"],d["cond"])))
        arrays={**{"early_"+k:v for k,v in early.items()},**{"late_"+k:v for k,v in late.items()},
                "keep_late":keep,"tr":tr,"te":te}
        path=OUT/f"plan_T{held}.npz"
        old.save_arrays(path,arrays)
        rules["files"][str(held)]=dict(archives=hashes,plan_hash=old.base.digest(path),weight=w,early_sources=observations,
              early=len(early["donor"]),late=len(late["donor"]),budget_matched_late=len(keep))
        print(f"T{held} early {len(early['donor'])}, late {len(late['donor'])}, equal-budget late {len(keep)}, "
              f"supported early intervals {[b.details['eligible_intervals'] for b in banks]}",flush=True)
    old.write_json(OUT/"protocol.json",rules)


def decide(gate_scores,side_scores,w):
    gate = exp.fuse(gate_scores,w).argmax(axis=1)
    side = exp.fuse(side_scores,w)[:,:2].argmax(axis=1)
    return np.where(gate==2,2,side)


def run(held):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol=json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    sources=protocol["files"][str(held)]
    assert reference_checks(held)==sources["archives"]
    assert protocol["hashes"][Path(__file__).name]==old.base.digest(Path(__file__))
    plan=OUT/f"plan_T{held}.npz"
    assert old.base.digest(plan)==sources["plan_hash"]
    x,v,y,tr,te,w,real_scores,banks,draws,early,_,keep=inputs(held)
    with np.load(plan) as archived:
        for k,values in early.items():
            np.testing.assert_array_equal(archived["early_"+k],values)
        np.testing.assert_array_equal(archived["keep_late"],keep)
    paths=previous_files(held)
    _,keys,_=exp.params(held)
    code_id=old.base.digest(OUT/"protocol.json")
    def classify(feats,labels):
        return exp.readout(np.vstack([x]+feats),v,np.concatenate([y]+labels),keys)
    for seed in (0,)+tuple(SEEDS):
        path=OUT/f"fit_T{held}_s{seed}.npz"
        if path.exists() and path.with_suffix(".json").exists() and verified(path)["protocol"]==code_id:
            print(f"T{held} seed {seed} verified",flush=True)
            continue
        out=dict(tr=tr,te=te,scores_real=real_scores,pred_real=exp.fuse(real_scores,w).argmax(1))
        logs={}
        for arm in (("time","wear") if seed==0 else ("single","two","mono")):
            tag=arm if seed==0 else f"{arm}_{seed}"
            group="F" if seed==0 else ("H" if arm=="mono" else "G")
            with np.load(paths[group]) as bank:
                lf=bank["samples_"+tag]
                archived_late=bank["scores_"+tag]
            samples=[]; source_logs=[]
            for b,d in zip(banks,draws):
                if seed==0:
                    fake=d[arm+"_x"]
                    info=b.order_stats(fake,d["cond"])
                else:
                    fake,info=gen.generate(b,d,seed,serial=arm!="single",monotone=.5 if arm=="mono" else 0.)
                samples.append(fake)
                source_logs.append(dict(donor=b.tool,**info))
            ef=np.vstack(samples)
            ey=np.zeros(len(ef),dtype=int); ly=np.full(len(lf),2,dtype=int)
            late=classify([lf],[ly])
            np.testing.assert_allclose(late,archived_late,rtol=1e-6,atol=1e-6)
            early_only=classify([ef],[ey])
            joint=classify([ef,lf],[ey,ly])
            matched=classify([ef,lf[keep]],[ey,ly[keep]])
            for rule,(gate,side) in dict(late=(late,real_scores),strict=(joint,real_scores),stage=(joint,early_only),
                                         isolated=(late,early_only),matched_strict=(matched,real_scores),
                                         matched_stage=(matched,early_only)).items():
                out[f"pred_{arm}_{rule}"]=decide(gate,side,w)
            if arm!="time":
                with np.load(paths["boundary"]) as previous:
                    np.testing.assert_array_equal(out[f"pred_{arm}_late"],previous["pred_"+tag])
            np.testing.assert_array_equal(out[f"pred_{arm}_strict"]==2,out[f"pred_{arm}_stage"]==2)
            for name,values in (("early",early_only),("joint",joint),("matched",matched),("late",late)):
                out[f"scores_{arm}_{name}"]=values
            out["early_features_"+arm]=ef
            logs[arm]=source_logs
            print(f"T{held} seed {seed} {arm} done",flush=True)
        old.save_arrays(path,out)
        old.write_json(path.with_suffix(".json"),dict(sha256=old.base.digest(path),protocol=code_id,logs=logs))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=("prepare","4","5","6"))
    step=parser.parse_args().step
    with threadpool_limits(limits=1):
        if step=="prepare":
            prepare()
        else:
            run(int(step))
