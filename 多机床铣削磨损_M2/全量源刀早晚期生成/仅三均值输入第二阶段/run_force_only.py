"""M2 full-source input ablation. Labels from the held tool are used in the separate scoring script."""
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
sys.path.insert(0,str(HERE.parent/"固定第一阶段_早中期核心"))
import run_experiment as old
import early_core
import force_decoder

OUT = HERE/"results"
SETTINGS = (("natural","uda"),("natural","source"),("balanced","uda"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol():
    prior = read(old.OUT/"protocol.json")
    assert prior["signature"] == sha256(json.dumps(old.protocol(),sort_keys=True).encode()).hexdigest()
    return dict(source_protocol=prior["signature"], representation="wear66", primary="natural/uda", settings=SETTINGS,
                seeds=old.SEEDS, arms=force_decoder.ARMS,
                frozen="All training-time and final original 3-D stage-one outputs, both real and augmented sample allocation, source-fitted transforms, SVM weights, UDA and fusion are fixed. Both early and late synthetic cores are replaced.",
                heads="Residual removes h from the core head but retains the interpolated core and original stage limit. Direct is an unbounded MLP in standardized core space with strictly three force inputs; no sample-specific anchor, limit, noise or other input at inference.",
                training="Original WGAN critics, same initial critic parameters and random streams, moment and anchor regularizers, 180 generator and 360 critic steps. No early/middle supervision. Direct baseline starts at zero core, original and residual start at their respective anchors.",
                widths="Two 40-unit hidden layers by default. 3-55-70-30 has exactly as many trainable parameters as 84-40-40-30. Residual and direct in each pair share initialization.",
                interventions="Exchange the force correction or entire force within stage, then separately substitute the uncorrected force for the core head only and refit the auxiliary SVM.",
                diagnostics="Real source references: per-stage core RMSE and within-stage RMS spread relative to measured references. Strict decoder, offline only: predict measured test core from measured test means, evaluate early and late equally against a source constant. Target labels for scoring only.",
                aggregation="Equal seeds within each held tool, equal tools. Primary endpoints accuracy/Macro-F1, ancillary auxiliary scores, T5 early-to-middle, seed/individual tool contrasts.",
                code={p.name:old.base.digest(p) for p in (Path(__file__),Path(force_decoder.__file__),Path(early_core.__file__))})


def train(held,signature):
    start=time.monotonic()
    output=OUT/f"T{held}.npz"
    audit_path=output.with_suffix(".json")
    if output.is_file() and audit_path.is_file():
        previous=read(audit_path)
        if previous["signature"]==signature and previous["sha256"]==old.base.digest(output):
            return f"T{held} verified"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original=old.OUT/f"T{held}_wear66.npz"
    audit=read(original.with_suffix(".json"))
    assert audit["arrays_sha256"]==old.base.digest(original) and audit["signature"]==read(old.OUT/"protocol.json")["signature"]
    meta=pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(meta.signal_row,np.arange(len(meta)))
    tools=meta.tool.to_numpy()
    tr,te=np.flatnonzero(tools!=held),np.flatnonzero(tools==held)
    fit=meta.iloc[tr].reset_index(drop=True)
    y=fit.stage_code.to_numpy(int)
    spec=read(old.archive.OUT/"selected.json")[str(held)]
    assert len(tr)==1856 and len(te)==928 and spec["sources"]==sorted(fit.tool.unique())
    keys=tuple(tuple(cfg[1:3]) for cfg in (spec["mean_config"],spec["base_configs"][0]))
    q=np.load(old.HERE/"process_conditions.npy")
    x,v,cell=old.project(meta,tr,te,spec,"wear66",q)
    wear,_=old.gan.wear_coordinates(fit)
    bank=old.gan.SourceBank(x,fit,q[tr],wear)
    counts=[(np.count_nonzero(y==s)+1)//2 for s in old.gan.MINORITY]
    draw=old.fixed_draws(bank,counts,spec["sources"])["nonlinear"]
    fake_y=y[draw.ref]
    ids=tr[np.column_stack((draw.ref,draw.left,draw.right))]
    saved=dict(tr=tr,te=te,ids=ids,fake_y=fake_y,fraction=draw.fraction,source_reference_core=x[draw.ref,3:],
               measured_test_core=v[:,3:],
               source_core_center=np.mean([x[y==s,3:].mean(0) for s in old.gan.MINORITY],axis=0))
    logs=[]
    with np.load(original) as prev:
        for name,value in (("tr",tr),("te",te),("source_y",y),("cell_weights",cell),("ids_nonlinear",ids),
                           ("fraction",draw.fraction),("fake_y",fake_y)):
            np.testing.assert_array_equal(value,prev[name])
        policies={}
        for policy in ("natural","balanced"):
            mass=cell if policy=="balanced" else np.ones(len(y))
            base=old.score_heads(x,v,y,mass,keys)
            shift,_=old.adapt_real_only(x,v,y,mass,keys,base)
            np.testing.assert_array_equal(shift,prev["shift_"+policy])
            added=np.array([mass[y==s].mean() for s in range(3)])[fake_y]
            np.testing.assert_array_equal(added,prev["fake_weights_"+policy])
            policies[policy]=(np.r_[mass,added],shift)
        labels=np.r_[y,fake_y]

        def score(arm,seed,fake,legacy=False):
            assert np.isfinite(fake).all() and len(fake)==len(fake_y)
            if legacy:
                np.testing.assert_array_equal(fake,prev[f"x_{arm}_{seed}"])
            else:
                np.testing.assert_array_equal(fake[:,:3],prev[f"x_two_{seed}"][:,:3])
            saved[f"x_{arm}_{seed}"]=fake
            joined=np.vstack((x,fake))
            for policy,regime in SETTINGS:
                mass,shift=policies[policy]
                xx=joined+shift[labels] if regime=="uda" else joined
                key=f"s_{policy}_{regime}_{arm}_{seed}"
                if legacy:
                    scores=old.score_heads(xx,v,labels,mass,keys)
                    np.testing.assert_array_equal(scores,prev[key])
                else:
                    # The frozen force columns, weights and target rows were verified above.
                    # Fit only the changed SVM and use the exact paired original force scores.
                    train_core=np.ascontiguousarray(xx[:,3:])
                    test_core=np.ascontiguousarray(v[:,3:])
                    core=old.base.svm_scores(train_core,test_core,labels,mass,[keys[1]])[keys[1]]
                    scores=np.stack((prev[f"s_{policy}_{regime}_two_{seed}"][0],core))
                assert scores.shape==(2,928,3) and np.isfinite(scores).all()
                saved[key]=scores

        interp=bank.interpolate(draw)
        score("interp",0,interp,True)
        for seed in old.SEEDS:
            single,_=old.gan.generate(bank,"nonlinear","nonlinear",draw,seed,False)
            score("single",seed,single,True)
            original_sample,tape=early_core.fit(bank,draw,seed)
            np.testing.assert_array_equal(original_sample,prev[f"x_two_{seed}"])
            assert len(tape)==old.gan.STEPS*(old.gan.CRITICS+1)+1
            score("fixed_interp",seed,np.column_stack((original_sample[:,:3],interp[:,3:])))
            for arm,(layout,_) in force_decoder.ARMS.items():
                sample,anchor_force,log,head=force_decoder.fit(bank,draw,seed,arm,tape)
                score(arm,seed,sample,legacy=arm=="two")
                score(arm+"_mu0",seed,anchor_force)
                if arm=="two":
                    historical=next(r for r in audit["training"] if r["arm"]=="two" and r["seed"]==seed)
                    # The archive exchanged delta before float32 addition. Here we exchange
                    # (stored force - anchor), using the actual force seen by every decoder.
                    log["archived_swap_rms_difference"]=abs(log["swap_correction_core_rms"]-historical["shuffled_link_core_rms"])
                    np.testing.assert_allclose(log["swap_correction_core_rms"],historical["shuffled_link_core_rms"],
                                               rtol=1e-5,atol=np.finfo(np.float32).eps)
                if layout=="direct":
                    # Offline reconstruction diagnostic only. No target data are supplied to either GAN optimizer.
                    with torch.no_grad():
                        saved[f"reconstruct_{arm}_{seed}"]=head(torch.tensor(v[:,:3],dtype=torch.float32)).numpy()
                logs.append(dict(arm=arm,seed=seed,**log))
            print(f"T{held} seed {seed} verified ({time.monotonic()-start:.0f}s)",flush=True)
    old.save_arrays(output,saved)
    old.write_json(audit_path,dict(signature=signature,sha256=old.base.digest(output),held=held,sources=spec["sources"],
                                   source_counts=np.bincount(y).tolist(),added=np.bincount(fake_y,minlength=3).tolist(),
                                   weight=spec["weight"],diagnostics=logs,legacy_replay_exact=True,all_main_scores_exact=True))
    return f"T{held} complete"


def one(held,signature):
    with threadpool_limits(limits=1):
        return train(held,signature)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    doc=protocol()
    signature=sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()
    old.write_json(OUT/"protocol.json",dict(signature=signature,**doc))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job in as_completed([pool.submit(one,held,signature) for held in (4,5,6)]):
            print(job.result(),flush=True)


if __name__=="__main__":
    main()
