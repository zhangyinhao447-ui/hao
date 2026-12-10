"""Score frozen predictions and late-stage feature quality; verify reference files and matched plans."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_transfer import HERE, OUT, BASES, METHODS, FIXED, bd

READOUTS = ("direct_base", "current_base", "current_candidate", "direct_final", "current_final")
COMPARISONS = (("parallel_off", "serial_off"), ("parallel_on", "serial_on"),
               ("fixed_parallel", "fixed_serial"), ("serial_on", "serial_off"),
               ("parallel_off", "parallel_on"), ("serial_on", "fixed_serial"),
               ("parallel_off", "fixed_serial"))
METRICS = ("acc", "macro", "early", "middle", "late", "late_precision", "late_f1", "early_mid", "mid_late", "late_mid")


def save_csv(name, rows):
    pd.DataFrame(rows).to_csv(HERE/name, index=False, encoding="utf-8-sig", float_format="%.10g")


def metrics(y, pred):
    m = bd.previous_metrics.metrics(y, pred)
    m["late_precision"] = 100*np.sum((y==2) & (pred==2))/np.sum(pred==2)
    return {k:m[k] for k in METRICS}


def aggregate(frame, groups, columns):
    by_fold = frame.groupby([*groups, "held"], sort=False)[list(columns)].mean().reset_index()
    overall = by_fold.groupby(groups, sort=False)[list(columns)].mean().reset_index()
    return overall, by_fold


def run():
    meta, process = bd.metadata()
    fits, all_rows, perf, deltas, all_flips, quality, protection, survival = [], [], [], [], [], [], [], []
    sha = bd.digest(HERE/"run_transfer.py")
    for held in (4,5,6):
        base, _, plan = bd.audit.fold(held)
        te, tr = base["te"], base["tr"]
        test = meta.iloc[te]
        y = test.stage_code.to_numpy()
        assert len(test) == 928 and test.tool.eq(held).all()
        banks, _ = bd.fold_banks(base, meta, process, held)
        rows_late = te[y==2]
        physical, scale = bd.audit.conditions(plan, meta, process)
        qdist = np.linalg.norm((physical[:,None]-process[rows_late][None])/scale[:,None], axis=2)
        wdiff = abs(plan["wear"][:,None]-meta.wear.to_numpy()[rows_late][None])
        eligible = (qdist <= 1.5) & (wdiff <= 5.)
        assert eligible.any(1).all() and eligible.any(0).all()
        matched = np.array([np.lexsort((rows_late,qd,np.where(valid,wd,np.inf)))[0]
                            for qd,wd,valid in zip(qdist,wdiff,eligible)])
        for seed in bd.SEEDS:
            p = OUT/f"T{held}_s{seed}.npz"
            z = bd.audit.data(p)
            info = json.loads(p.with_suffix(".json").read_text(encoding="utf8"))
            assert info["code"]==sha and set(info["source_tools"])=={4,5,6}-{held}
            for dep,sig in info["inputs"].items():
                assert bd.digest(HERE.parent/dep)==sig
            for key,target in (("te",te),("tr",tr),("donor",plan["donor"]),("left",plan["left"]),("right",plan["right"])):
                np.testing.assert_array_equal(z[key],target)
            fits.extend(dict(held=held,seed=seed,**log) for log in info["training"])
            ctx=dict(held=held,seed=seed)
            frame=pd.DataFrame(dict(**ctx,file=test.file.to_numpy(),truth=y))
            for name in ("real","interp"):
                pred=z["current_"+name]
                frame["current_final_"+name]=pred
                perf.append(dict(**ctx,arm=name,readout="current_final",**metrics(y,pred)))
            for name in METHODS:
                for rd in READOUTS:
                    pred=z[f"{rd}_{name}"]
                    assert np.isin(pred,[0,1,2]).all()
                    frame[f"{rd}_{name}"]=pred
                    perf.append(dict(**ctx,arm=name,readout=rd,**metrics(y,pred)))
                for stage in ("ref","candidate","final"):
                    features=z[f"{stage}_{name}"]
                    q=bd.previous_metrics.feature_metrics(plan,eligible,matched,base["target_x"][y==2],features)
                    stats = [bank.order_stats(features[use],plan["cond"][use])
                             for bank in banks for use in (plan["donor"]==bank.tool,)]
                    quality.append(dict(**ctx,arm=name,stage=stage,plans=len(features),
                                        inversions=sum(v["violations"] for v in stats),order_pairs=sum(v["pairs"] for v in stats),**q))
                step=z["step_"+name]
                assert set(np.unique(step))<={0.,.0625,.125,.25,.5,1.}
                protection.append(dict(**ctx,arm=name,count=len(step),core_updates=int(np.sum(step>0)),full_step=int(np.sum(step==1)),
                                       changed_candidate_to_final=int(np.sum(z["current_candidate_"+name]!=z["current_final_"+name])),
                                       changed_base_to_final=int(np.sum(z["current_base_"+name]!=z["current_final_"+name]))))
            for name in FIXED:
                for stage in ("ref","candidate","final"):
                    np.testing.assert_array_equal(z[f"{stage}_{name}"][:,:3],z["ref_serial_on"][:,:3])
                np.testing.assert_array_equal(z["spectrum_"+name],z["spectrum_serial_on"])
            for ref,alt in COMPARISONS:
                for rd in READOUTS:
                    before,after=z[f"{rd}_{ref}"],z[f"{rd}_{alt}"]
                    flags=before!=after
                    fixed=flags & (after==y)
                    harmed=flags & (before==y)
                    am,bm=metrics(y,after),metrics(y,before)
                    row=dict(**ctx,reference=ref,arm=alt,readout=rd,changed=int(flags.sum()),
                             fixed=int(fixed.sum()),harmed=int(harmed.sum()))
                    for key in ("acc","macro","late","early","late_precision","late_f1"):
                        row[key+"_pp"]=am[key]-bm[key]
                    np.testing.assert_allclose(row["acc_pp"],100*(row["fixed"]-row["harmed"])/len(y),atol=1e-12)
                    deltas.append(row)
                    for i in np.flatnonzero(flags):
                        all_flips.append(dict(**ctx,reference=ref,arm=alt,readout=rd,file=test.file.iloc[i],
                                              truth=y[i],before=before[i],after=after[i],corrected=int(fixed[i]),harmed=int(harmed[i])))
            for i in np.flatnonzero(z["direct_base_parallel_off"]!=z["direct_base_serial_off"]):
                survival.append(dict(**ctx,file=test.file.iloc[i],truth=y[i],direct_parallel=z["direct_base_parallel_off"][i],
                                     direct_serial=z["direct_base_serial_off"][i],current_parallel=z["current_base_parallel_off"][i],
                                     current_serial=z["current_base_serial_off"][i],final_parallel=z["current_final_parallel_off"][i],
                                     final_serial=z["current_final_serial_off"][i]))
            all_rows.append(frame)
    files=pd.concat(all_rows,ignore_index=True)
    assert len(files)==8352 and files.file.nunique()==2784 and not files.duplicated(["file","seed"]).any()
    previous=pd.read_csv(bd.HERE/"全部逐文件预测.csv.gz")
    audit=files.merge(previous[["held","seed","file","truth","protected_original","single_original","wear_original","real_original"]],
                      on=["held","seed","file","truth"],validate="one_to_one")
    assert len(audit)==len(files)
    for new,old in (("current_final_serial_on","protected"),("current_base_parallel_off","single"),
                    ("current_final_interp","wear"),("current_final_real","real")):
        np.testing.assert_array_equal(audit[new],audit[old+"_original"])
    early_late_path=(HERE.parent/"全量源刀早晚期生成"/"仅三均值输入第二阶段"/"results"/"主试验逐文件判决.csv.gz")
    historical=pd.read_csv(early_late_path,usecols=["tool","seed","file","stage_code","single","res3"])
    historical=historical.rename(columns={"tool":"held","stage_code":"truth","single":"previous_single","res3":"previous_serial"})
    join=["held","seed","file","truth"]
    paired_old=historical.merge(files[join+["current_final_real","current_final_interp","current_final_parallel_off",
                                       "current_final_serial_off","current_final_serial_on","current_final_fixed_serial"]],
                                on=join,validate="one_to_one")
    assert len(paired_old)==8352
    old_flips=paired_old.loc[paired_old.previous_single.ne(paired_old.previous_serial)]
    assert len(old_flips)==3 and old_flips.held.eq(6).all()
    save_csv("旧早晚期增强三次改判的去向.csv",old_flips)
    files.to_csv(HERE/"逐文件配对预测.csv.gz",index=False,encoding="utf-8-sig")
    perf=pd.DataFrame(perf)
    summary,fold=aggregate(perf,["arm","readout"],METRICS)
    save_csv("三刀等权结果.csv",summary)
    save_csv("逐刀结果.csv",fold)
    save_csv("逐刀逐种子.csv",perf)
    paired=pd.DataFrame(deltas)
    cols=["reference","arm","readout"]
    changes=paired.groupby(cols,sort=False)[["changed","fixed","harmed"]].sum()
    pp=paired.groupby(cols,sort=False)[["acc_pp","macro_pp","late_pp","early_pp","late_precision_pp","late_f1_pp"]].mean()
    changes=changes.join(pp).reset_index()
    save_csv("配对变化汇总.csv",changes)
    save_csv("配对变化逐刀逐种子.csv",paired)
    save_csv("改判文件.csv",all_flips)
    save_csv("旧五次改判的去向.csv",survival)
    assert len(survival)==5
    qual=pd.DataFrame(quality)
    qcols=["generated_to_real","real_to_generated","matched_mu","matched_core","core_closer","core_change_rms"]
    qoverall,_=aggregate(qual,["arm","stage"],qcols)
    qoverall=qoverall.merge(qual.groupby(["arm","stage"],sort=False)[["inversions","order_pairs"]].sum().reset_index(),
                            on=["arm","stage"],validate="one_to_one")
    save_csv("晚期核心质量.csv",qoverall)
    save_csv("源刀边界保护.csv",protection)
    save_csv("训练核验.csv",fits)
    nfits=pd.DataFrame(fits).groupby("part").size().to_dict()
    check=dict(folds=[4,5,6],seeds=list(bd.SEEDS),files=2784,paired_file_seeds=len(files),
               added_late_per_fold=[186,205,195],generation_by_part=nfits,existing_predictions_verified=True,
               held_tool_labels_used_for_model_fitting=False,early_late_history_sha256=bd.digest(early_late_path),
               runner=sha,scorer=bd.digest(Path(__file__)))
    (HERE/"核验.json").write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding="utf8")
    print(summary.query("readout=='current_final'")[["arm","acc","macro","early","late","late_f1"]].to_string(index=False))
    print(changes.query("readout=='current_final'").to_string(index=False))
    print(pd.DataFrame(survival).to_string(index=False))
    print(qoverall.query("stage=='final'")[["arm","core_closer","matched_core","inversions","order_pairs"]].to_string(index=False))
    print(check)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
