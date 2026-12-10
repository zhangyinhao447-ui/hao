"""Regenerate matched late features and re-fit all SVMs with the calibrated measured reference."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from local_reference import HERE,OUT,SEEDS,old,exp,gen,verified,old_paths,fractions,fuse_gap,reference_side,combine
from run_augmentation import fold_banks


def run(held):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock=json.loads((OUT/"locked.json").read_text(encoding="utf-8"))
    assert lock["protocol"]==old.base.digest(OUT/"protocol.json")
    assert lock["selection_file"]==old.base.digest(HERE/"源刀双向互验.csv")
    protocol=json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    for module in (HERE/"local_reference.py",Path(exp.__file__),Path(gen.__file__)):
        assert old.base.digest(module)==protocol["files"][module.name]
    c=lock["folds"][str(held)]
    paths=old_paths(held)
    info={k:verified(p) for k,p in paths.items()}
    hashes={k:i["sha256"] for k,i in info.items()}
    assert c["real_mapping"]==hashes["E"] and info["boundary"]["rule"]=="real_gap"
    assert all(info["boundary"]["dependencies"][k]==hashes[k] for k in ("E","F","G","H"))
    meta=pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    process=np.load(old.HERE/"process_conditions.npy")
    _,keys,_=exp.params(held)
    with np.load(paths["E"]) as z:
        tr,te,y,x,v,w=[z[k] for k in ("tr","te","source_y","source_x","target_x","w")]
        dom=meta.tool.to_numpy()[tr]
        assert len(tr)==1856 and len(te)==928 and not np.intersect1d(tr,te).size
        assert set(dom)==set(c["sources"]) and set(meta.tool.iloc[te])=={held}
        assert float(w)==c["weight"]
        banks,draws=fold_banks(z,meta,process,held)
        measured=exp.readout(x,v,y,keys)
        np.testing.assert_allclose(measured,z["scores_E"],rtol=1e-6,atol=1e-6)
    plan={k:np.concatenate([d[k] for d in draws]) for k in draws[0]}
    with np.load(paths["F"]) as f:
        for k,a in plan.items():
            np.testing.assert_array_equal(a,f[k])
    assert np.isin(plan["left"],tr).all() and np.isin(plan["right"],tr).all()
    assert (meta.stage_code.iloc[plan["left"]]==2).all() and (meta.stage_code.iloc[plan["right"]]==2).all()
    gap=fuse_gap(measured,w)
    votes,rad=fractions(x,v,y,dom)
    base_side=(gap<0).astype(int)
    side=reference_side(gap,votes,c["band"],c["quorum"])
    perm=np.random.default_rng(1103).permutation(len(v))
    shuffled,_=fractions(x,v[perm],y,dom)
    np.testing.assert_array_equal(side[perm],reference_side(gap[perm],shuffled,c["band"],c["quorum"]))
    yy=np.r_[y,np.full(len(plan["donor"]),2,int)]
    deps=dict(archives=hashes,lock=old.base.digest(OUT/"locked.json"),runner=old.base.digest(Path(__file__)))
    for seed in (0,)+tuple(SEEDS):
        output=OUT/f"fit_T{held}_s{seed}.npz"
        if output.is_file() and output.with_suffix(".json").is_file() and verified(output)["dependencies"]==deps:
            print(f"T{held} {seed} verified",flush=True)
            continue
        values=dict(tr=tr,te=te,gap=gap,votes=votes,radius=rad,side=side,source_tools=np.unique(dom))
        logs={}
        for arm in (("real","time","wear") if seed==0 else ("single","two","mono")):
            if arm=="real":
                score=measured
                tag="real"
            else:
                if seed==0:
                    fake=plan[arm+"_x"]
                    tag=arm
                    group="F"
                else:
                    local=[gen.generate(b,d,seed,arm!="single",.5 if arm=="mono" else 0.) for b,d in zip(banks,draws)]
                    fake=np.vstack([a for a,_ in local])
                    logs[arm]=[dict(donor=b.tool,**audit) for b,(_,audit) in zip(banks,local)]
                    tag=f"{arm}_{seed}"
                    group="H" if arm=="mono" else "G"
                score=exp.readout(np.vstack((x,fake)),v,yy,keys)
                with np.load(paths[group]) as old_result:
                    diff=float(np.max(abs(fake-old_result["samples_"+tag])))
                    np.testing.assert_allclose(fake,old_result["samples_"+tag],atol=1e-6,rtol=0)
                    np.testing.assert_allclose(score,old_result["scores_"+tag],atol=1e-6,rtol=1e-6)
                values["fake_replay_max_"+arm]=np.array(diff)
                values["features_"+arm]=fake
            gate=exp.fuse(score,w).argmax(1)
            previous=combine(gate,base_side)
            revised=combine(gate,side)
            if arm!="time":
                with np.load(paths["boundary"]) as archive:
                    np.testing.assert_array_equal(previous,archive["pred_"+tag])
            np.testing.assert_array_equal(revised==2,previous==2)
            values.update({f"scores_{arm}":score,f"pred_{arm}":revised,f"old_{arm}":previous})
            print(f"T{held} seed {seed} {arm} finished",flush=True)
        old.save_arrays(output,values)
        old.write_json(output.with_suffix(".json"),dict(sha256=old.base.digest(output),dependencies=deps,
            stage_counts=[0,0,len(plan["donor"])],config=c,logs=logs))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("held",type=int,choices=(4,5,6))
    with threadpool_limits(limits=1):
        run(parser.parse_args().held)
