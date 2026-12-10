"""Score locked predictions and matched conditional feature distances after fitting."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix, f1_score

from experiment import HERE, OUT, CAL, PRIOR, ARMS, SEEDS, audit, local, metadata, write_table


def metrics(truth,pred):
    cm=confusion_matrix(truth,pred,labels=[0,1,2])
    assert cm.sum()==928
    rec=cm.diagonal()/cm.sum(1)*100
    f1=200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    np.testing.assert_allclose(f1.mean(),100*f1_score(truth,pred,labels=[0,1,2],average="macro"))
    return dict(acc=cm.trace()/len(truth)*100,macro=f1.mean(),early=rec[0],middle=rec[1],late=rec[2],
                late_f1=f1[2],early_mid=cm[0,1],mid_late=cm[1,2],late_mid=cm[2,1],correct=cm.trace())


def feature_metrics(plan,eligible,matched,real,features):
    has=eligible.any(axis=1)
    within=np.where(eligible,cdist(features*audit.BRANCH_WEIGHTS,real*audit.BRANCH_WEIGHTS),np.inf)
    diff=features[has]-real[matched]
    core_error=np.mean(diff[:,3:]**2,axis=1)
    before=np.mean((plan["wear_x"][has,3:]-real[matched,3:])**2,axis=1)
    return dict(generated_to_real=within.min(axis=1)[has].mean(),
                real_to_generated=within.min(axis=0)[eligible.any(axis=0)].mean(),
                matched_mu=np.sqrt(np.mean(diff[:,:3]**2,axis=1)).mean(),
                matched_core=np.sqrt(core_error).mean(),core_closer=100*(core_error<before).mean(),
                core_change_rms=np.sqrt(np.mean((features[:,3:]-plan["wear_x"][:,3:])**2)))


def classification():
    meta,process=metadata()
    classes,distances,changes,files,logs=[],[],[],[],[]
    readouts=[]
    prior_scores=pd.read_csv(CAL/"逐刀逐种子.csv")
    prior_dist=pd.read_csv(PRIOR/"特征质量_逐刀逐种子.csv")
    for held in (4,5,6):
        base,_,plan=audit.fold(held)
        te=base["te"]
        truth=meta.stage_code.to_numpy()[te]
        rows=te[truth==2]
        real=base["target_x"][truth==2]
        _,svm_keys,_=local.exp.params(held)
        lock=audit.data(CAL/"results"/f"fit_T{held}_s0.npz")["side"]
        augmented_y=np.r_[base["source_y"],np.full(len(plan["donor"]),2)]
        q,scale=audit.conditions(plan,meta,process)
        qd=np.linalg.norm((q[:,None]-process[rows][None])/scale[:,None],axis=2)
        wd=abs(plan["wear"][:,None]-meta.wear.to_numpy()[rows][None])
        for seed in SEEDS:
            path=OUT/f"comparison_T{held}_s{seed}.npz"
            z=audit.data(path)
            info=json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            for arm,details in info["logs"].items():
                logs.extend(dict(held=held,seed=seed,arm=arm,**d) for d in details)
            np.testing.assert_array_equal(te,z["te"])
            frame=pd.DataFrame(dict(held=held,seed=seed,file=meta.file.to_numpy()[te],truth=truth))
            fixed_global=None
            for arm in ARMS:
                pred=z[f"pred_{arm}"]
                frame[arm]=pred
                out=metrics(truth,pred)
                classes.append(dict(held=held,seed=seed,arm=arm,**out))
                if arm in ("real","wear","single","mono"):
                    p=prior_scores.query("held==@held & seed==@seed & arm==@arm & readout=='pred'").iloc[0]
                    np.testing.assert_allclose([out[k] for k in out],p[list(out)].to_numpy(float),rtol=0,atol=1e-6)
                if arm=="real":
                    continue
                xnew=z[f"features_{arm}"]
                scores=local.exp.readout(np.vstack((base["source_x"],xnew)),base["target_x"],augmented_y,svm_keys)
                fused=local.exp.fuse(scores,float(base["w"])).argmax(axis=1)
                np.testing.assert_array_equal(pred,local.combine(fused,lock))
                if arm=="mono":
                    fixed_global=scores[0]
                if arm in ("mu_only","parallel","revised"):
                    np.testing.assert_array_equal(scores[0],fixed_global)
                for branch,score in zip(("global","core"),scores):
                    readouts.append(dict(held=held,seed=seed,arm=arm,branch=branch,**metrics(truth,score.argmax(axis=1))))
                for tol in (2.5,5.,10.):
                    eligible=(qd<=1.5)&(wd<=tol)
                    matches=np.asarray([np.lexsort((rows,qd[i],np.where(eligible[i],wd[i],np.inf)))[0]
                                        for i in np.flatnonzero(eligible.any(axis=1))])
                    d=feature_metrics(plan,eligible,matches,real,z[f"features_{arm}"])
                    distances.append(dict(held=held,seed=seed,arm=arm,tolerance=tol,plans=len(q),
                                          eligible_plans=eligible.any(axis=1).sum(),eligible_real=eligible.any(axis=0).sum(),**d))
                    original={"wear":"interpolation","mono":"two_mono","single":"single"}.get(arm)
                    if original:
                        prev=prior_dist.query("tool==@held & seed==@seed & arm==@original & tolerance_um==@tol").iloc[0]
                        keys=["generated_to_real","real_to_generated","matched_mu","matched_core"]
                        np.testing.assert_allclose([d[k] for k in keys],prev[keys].to_numpy(float),atol=1e-8,rtol=1e-8)
            for baseline in ("wear","single","mono","mu_only","parallel"):
                before=frame[baseline].to_numpy()
                after=frame.revised.to_numpy()
                changes.append(dict(held=held,seed=seed,reference=baseline,changed=(before!=after).sum(),
                                    corrected=((before!=truth)&(after==truth)).sum(),
                                    introduced=((before==truth)&(after!=truth)).sum()))
            files.append(frame)
    c=pd.DataFrame(classes)
    d=pd.DataFrame(distances)
    fold=c.groupby(["arm","held"],sort=False).mean(numeric_only=True).drop(columns="seed")
    overall=fold.groupby("arm",sort=False).mean()
    fkeys=["generated_to_real","real_to_generated","matched_mu","matched_core","core_closer","core_change_rms"]
    dmean=d.groupby(["arm","tolerance","held"],sort=False)[fkeys].mean().groupby(["arm","tolerance"],sort=False).mean()
    for name,df in (("分类_逐刀逐种子.csv",c),("分类_逐刀.csv",fold.reset_index()),
                    ("分类_三刀等权.csv",overall.reset_index()),("特征距离_逐刀逐种子.csv",d),
                    ("特征距离_三刀等权.csv",dmean.reset_index()),("生成器训练与干预.csv",logs),
                    ("配对改判计数.csv",changes),("单分支分数核验.csv",readouts)):
        write_table(name,df)
    p=pd.concat(files,ignore_index=True)
    assert len(p)==8352 and p.file.nunique()==2784 and not p.duplicated(["file","seed"]).any()
    p.to_csv(HERE/"全部逐文件预测.csv.gz",index=False,compression="gzip",encoding="utf-8-sig")
    print(overall[["acc","macro","late","early"]].round(5).to_string())
    print(dmean.xs(5.,level="tolerance").round(5).to_string())


def wave_summary():
    df=pd.concat([pd.read_csv(OUT/f"wave_T{t}.csv") for t in (4,5,6)],ignore_index=True)
    assert df.file.nunique()==15 and len(df)==9*45 and not df.duplicated(["file","axis","arm"]).any()
    names=["peak_retained","abs_peak_db","amplitude_cosine","acf_rmse","high_median_N","core_rmse"]
    by=df.groupby("arm",sort=False)
    summary=by[names].median()
    summary["correct_peak_within_one_bin"]=by.same_bin_1.sum()
    summary["total_axes"]=by.size()
    summary["max_core_rmse"]=by.core_rmse.max()
    write_table("波形_逐文件逐方向.csv",df)
    write_table("波形_45组汇总.csv",summary.reset_index())
    print(summary.round(5).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("classification","waves","all"))
    part=p.parse_args().part
    if part in ("classification","all"):
        classification()
    if part in ("waves","all"):
        wave_summary()
