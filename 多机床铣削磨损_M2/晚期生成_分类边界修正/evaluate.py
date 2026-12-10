"""Offline, paired scoring after all source-only choices and generated features have been frozen."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boundary import HERE, OUT, PREV, FOLDS, SEEDS, audit, metadata, decisions, source_lock
from boundary import previous_metrics as metrics, votes, digest, table

FORMAL = ("real","wear","single","mono","revised","protected")
ABLATIONS = ("new_raw_old_scale","old_raw_new_scale","only_sv_changed","only_non_sv_changed",
             "wear_constraint_only","protected_native")


def compare_pair(truth,p,q):
    return dict(changes=int((p!=q).sum()),corrected=int(((p!=truth)&(q==truth)).sum()),
                introduced=int(((p==truth)&(q!=truth)).sum()))


def main():
    meta,process=metadata()
    class_rows,quality,flips,ablations,changes,orders,certificates,files=[],[],[],[],[],[],[],[]
    normalization_changes=[]
    for held in FOLDS:
        cfg=json.loads((OUT/f"source_lock_T{held}.json").read_text(encoding="utf8"))
        assert cfg["validation_sha256"]==digest(OUT/f"source_validation_T{held}.csv")
        assert cfg["rule_sha256"]==digest(HERE/"boundary.py") and cfg["selection_sha256"]==digest(HERE/"validate_sources.py")
        assert set(cfg["sources"])==set(FOLDS)-{held}
        w=source_lock(held)["weight"]
        b,_,plan=audit.fold(held)
        te=b["te"]
        truth=meta.stage_code.to_numpy()[te]
        real=b["target_x"][truth==2]
        late_rows=te[truth==2]
        physical,scale=audit.conditions(plan,meta,process)
        qdistance=np.linalg.norm((physical[:,None]-process[late_rows][None])/scale[:,None],axis=2)
        wear_delta=abs(plan["wear"][:,None]-meta.wear.to_numpy()[late_rows][None])
        for seed in SEEDS:
            path=OUT/f"boundary_T{held}_s{seed}.npz"
            z=audit.data(path)
            info=json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            predecessor=PREV/"results"/f"comparison_T{held}_s{seed}.npz"
            assert info["source_dependency"]==digest(predecessor)
            prev=audit.data(predecessor)
            orders.extend(info["order"])
            keys=dict(held=held,seed=seed)
            pred={}
            frame=pd.DataFrame(dict(held=held,seed=seed,file=meta.file.to_numpy()[te],run=meta.run.to_numpy()[te],
                                    wear=meta.wear.to_numpy()[te],truth=truth))
            for arm in FORMAL+ABLATIONS:
                for rule,mix,off in (("original",0.,0.),("source_selected",cfg["mix"],cfg["offset"])):
                    if rule=="source_selected" and arm not in FORMAL:
                        continue
                    pr=decisions(z["margins_"+arm],z["side"],mix,off)
                    pred[arm,rule]=pr
                    class_rows.append(dict(**keys,arm=arm,rule=rule,**metrics.metrics(truth,pr)))
                    if arm in FORMAL or arm=="protected_native":
                        frame[f"{arm}_{rule}"]=pr
            files.append(frame)
            for arm in FORMAL[:-1]:
                np.testing.assert_array_equal(pred[arm,"original"],prev["pred_"+arm])
            old=pred["mono","original"]
            new=pred["revised","original"]
            primary=pred["protected","original"]
            native=pred["protected_native","original"]
            for i in np.flatnonzero(native!=primary):
                normalization_changes.append(dict(**keys,file=frame.file.iloc[i],truth=truth[i],
                     protected_fixed_units=primary[i],protected_refit_units=native[i],
                     fixed_late_minus_mid=(votes(z["margins_protected"][i])[2]-votes(z["margins_protected"][i])[1]),
                     refit_late_minus_mid=(votes(z["margins_protected_native"][i])[2]-votes(z["margins_protected_native"][i])[1])))
            changed=np.flatnonzero(old!=new)
            late_mid=lambda m: votes(m)[:,2]-votes(m)[:,1]
            effect_raw=w*(z["raw_new"]-z["raw_old"])/z["scale_old"]
            effect_scale=w*z["raw_new"]*(1/z["scale_new"]-1/z["scale_old"])
            factors=np.array([.5,-.5,-1.])
            before=late_mid(z["margins_mono"])
            after=late_mid(z["margins_revised"])
            np.testing.assert_allclose(after-before,(effect_raw+effect_scale)@factors,atol=1e-12)
            for i in changed:
                contribution=(effect_raw[i]+effect_scale[i])*factors
                old_votes=votes(z["margins_mono"])[i]
                new_votes=votes(z["margins_revised"])[i]
                flips.append(dict(**keys,file=frame.file.iloc[i],truth=truth[i],old=old[i],new=new[i],
                                  old_late_minus_mid=before[i],new_late_minus_mid=after[i],
                                  old_late_minus_early=old_votes[2]-old_votes[0],new_late_minus_early=new_votes[2]-new_votes[0],
                                  contribution_01=contribution[0],contribution_02=contribution[1],contribution_12=contribution[2],
                                  raw_fit_delta=effect_raw[i]@factors,scale_delta=effect_scale[i]@factors,
                                  raw_only=pred["new_raw_old_scale","original"][i],
                                  scale_only=pred["old_raw_new_scale","original"][i],
                                  protected=pred["protected","original"][i],final=pred["protected","source_selected"][i]))
            for arm in ABLATIONS+("revised","protected"):
                alternative=pred[arm,"original"]
                ablations.append(dict(**keys,arm=arm,matched_new_on_original_flips=int((alternative[changed]==new[changed]).sum()),
                                      original_flip_count=len(changed),**compare_pair(truth,old,alternative)))
            for rule in ("original","source_selected"):
                for arm in ("wear","single","mono","revised"):
                    for comparator_rule in (("original",) if rule=="original" else ("original","source_selected")):
                        changes.append(dict(**keys,reference=arm,reference_rule=comparator_rule,method="protected",rule=rule,
                                            **compare_pair(truth,pred[arm,comparator_rule],pred["protected",rule])))
            for tol in (2.5,5.,10.):
                eligible=(qdistance<=1.5)&(wear_delta<=tol)
                chosen=np.array([np.lexsort((late_rows,qdistance[i],np.where(eligible[i],wear_delta[i],np.inf)))[0]
                                 for i in np.flatnonzero(eligible.any(1))])
                for arm in ("wear","single","mono","revised","protected","wear_constraint_only"):
                    if arm=="protected":
                        features=z["features_protected"]
                    elif arm=="wear_constraint_only":
                        features=np.column_stack((prev["features_revised"][:,:3],z["wear_projected"]))
                    else:
                        features=prev["features_"+arm]
                    stats=metrics.feature_metrics(plan,eligible,chosen,real,features)
                    quality.append(dict(**keys,arm=arm,tolerance=tol,**stats))
            active=z["support"]
            step=z["step"]
            min_old=(-z["ref_raw_at_old"][:,1:]).min(1)
            min_new=(-z["ref_raw_at_new"][:,1:]).min(1)
            certificates.append(dict(**keys,plans=len(active),support=active.sum(),inactive=(~active).sum(),
                        moved=(step>0).sum(),full=(step==1).sum(),partial=((step>0)&(step<1)).sum(),
                        left_old=(step==0).sum(),inactive_new_inside=((~active)&(min_new<1)).sum(),
                        median_old_margin=np.median(min_old),median_proposed_margin=np.median(min_new),
                        max_abs_refit_raw_drift=float(z["refit_raw_max"])))
    cls=pd.DataFrame(class_rows)
    pooled=pd.DataFrame(quality)
    square=pd.concat(files,ignore_index=True)
    assert len(square)==8352 and square.file.nunique()==2784 and not square.duplicated(["seed","file"]).any()
    square.to_csv(HERE/"全部逐文件预测.csv.gz",index=False,encoding="utf-8-sig",compression="gzip")
    grouped=cls.groupby(["arm","rule","held"],sort=False).mean(numeric_only=True).drop(columns="seed")
    total=grouped.groupby(["arm","rule"],sort=False).mean()
    cols=["generated_to_real","real_to_generated","matched_mu","matched_core","core_closer","core_change_rms"]
    q=pooled.groupby(["arm","tolerance","held"],sort=False)[cols].mean().groupby(["arm","tolerance"],sort=False).mean()
    for name, data in (("分类_逐刀逐种子.csv",cls),("分类_逐刀.csv",grouped.reset_index()),("分类_三刀等权.csv",total.reset_index()),
                       ("特征_逐刀逐种子.csv",pooled),("特征_三刀等权.csv",q.reset_index()),("原12次翻转的分数分解.csv",flips),
                       ("成因反事实.csv",ablations),("同文件净修正.csv",changes),("生成磨损顺序.csv",orders),
                       ("训练边界核验.csv",certificates),("重估分数尺度的翻转.csv",normalization_changes)):
        table(name,data)
    print(total.loc[[(a,r) for a in FORMAL for r in ("original","source_selected")],["acc","macro","late","early"]].round(4).to_string())
    print(q.xs(5.,level="tolerance").round(4).to_string())
    print(pd.DataFrame(certificates).sum(numeric_only=True)[["plans","support","moved","partial","inactive_new_inside"]].to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
