"""Score locked predictions and compare identical real target files across all augmentation arms."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from run_stages import BASE_FILE, RULES, SEEDS, previous_files
from stage_bank import HERE, OUT, FIX, exp, gen, old, verified

CLASS_NAMES = ("early","middle","late")
ARMS = ("time","wear","single","two","mono")


def summarize(truth,pred):
    cm=confusion_matrix(truth,pred,labels=[0,1,2])
    assert cm.sum()==len(truth)
    hit=cm.diagonal()
    recall=100*hit/cm.sum(1)
    precision=np.divide(100*hit,cm.sum(0),out=np.zeros(3),where=cm.sum(0)>0)
    f1=200*hit/(cm.sum(0)+cm.sum(1))
    assert abs(f1.mean()-100*f1_score(truth,pred,average="macro",labels=[0,1,2]))<1e-8
    ans=dict(acc=100*hit.sum()/len(truth),macro=f1.mean(),correct=int(hit.sum()))
    for k,name in enumerate(CLASS_NAMES):
        ans[name+"_recall"]=recall[k]
        ans[name+"_precision"]=precision[k]
        ans[name+"_f1"]=f1[k]
        for j,dest in enumerate(CLASS_NAMES):
            ans[name+"_to_"+dest]=int(cm[k,j])
    return ans


def csv(frame,name):
    frame.to_csv(HERE/name,index=False,encoding="utf-8-sig",float_format="%.10g")


def comparisons():
    pairs=[]
    for arm in ARMS:
        for a,b in (("late","strict"),("late","stage"),("strict","stage"),("late","matched_strict"),
                    ("late","matched_stage"),("stage","matched_stage"),("isolated","stage")):
            pairs.append((f"{arm}_{a}",f"{arm}_{b}"))
    for rule in RULES:
        for a,b in (("time","wear"),("wear","single"),("wear","two"),("wear","mono"),("single","two"),
                    ("single","mono"),("two","mono")):
            pairs.append((f"{a}_{rule}",f"{b}_{rule}"))
        pairs.append(("real",f"mono_{rule}"))
    return pairs


def main():
    protocol=json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    signature=old.base.digest(OUT/"protocol.json")
    records=pd.read_csv(BASE_FILE)
    assert records.file.is_unique and np.array_equal(records.signal_row,np.arange(len(records)))
    metrics,changes,files,quality,source_info,endpoint_info=[],[],[],[],[],[]
    for held in (4,5,6):
        pf=protocol["files"][str(held)]
        sources=pf["early_sources"]
        paths=previous_files(held)
        p=OUT/f"plan_T{held}.npz"
        assert old.base.digest(p)==pf["plan_hash"]
        with np.load(p) as plan:
            tr,te=plan["tr"],plan["te"]
            assert set(records.tool.iloc[te])=={held} and not np.intersect1d(tr,te).size
            for st,label in (("early",0),("late",2)):
                left,right=plan[st+"_left"],plan[st+"_right"]
                donor=plan[st+"_donor"]
                for ids in (left,right):
                    assert np.isin(ids,tr).all() and np.all(records.stage_code.iloc[ids]==label)
                    np.testing.assert_array_equal(records.tool.iloc[ids],donor)
                for i in range(len(donor)):
                    endpoint_info.append(dict(held=held,stage=label,donor=int(donor[i]),left=records.file.iloc[left[i]],
                                         right=records.file.iloc[right[i]],fraction_time=plan[st+"_time_fraction"][i],
                                         fraction_wear=plan[st+"_wear_fraction"][i],wear_um=plan[st+"_wear"][i],
                                         retained_fixed_total=st=="early" or i in plan["keep_late"]))
            truth=records.stage_code.to_numpy()[te]
        for s in sources:
            source_info.append(dict(held=held,donor=s["tool"],real_early=s["real"],fake_early=s["synthetic"],
                                eligible_intervals=s["eligible_intervals"],critic_reference_count=s["real_critic_reference_count"],
                                beta0=s["beta"][0],beta1=s["beta"][1],beta2=s["beta"][2],
                                block_wear_mae=s["block_oof_mae_um"],block_wear_rho=s["block_oof_spearman"]))
        cached={}
        for s in (0,)+tuple(SEEDS):
            path=OUT/f"fit_T{held}_s{s}.npz"
            audit=verified(path)
            assert audit["protocol"]==signature
            with np.load(path) as fit:
                np.testing.assert_array_equal(fit["te"],te)
                np.testing.assert_array_equal(fit["tr"],tr)
                cached[s]={k:fit[k] for k in fit.files if k.startswith(("pred_","scores_"))}
            for arm,logs in audit["logs"].items():
                for d in logs:
                    quality.append(dict(held=held,seed=s,arm=arm,**d))
        for seed in SEEDS:
            allpred={"real":cached[0]["pred_real"]}
            gapdata={}
            w=pf["weight"]
            for arm in ARMS:
                z=cached[0 if arm in ("time","wear") else seed]
                np.testing.assert_array_equal(z["pred_real"],allpred["real"])
                for rule in RULES:
                    allpred[arm+"_"+rule]=z[f"pred_{arm}_{rule}"]
                assert np.array_equal(allpred[arm+"_strict"]==2,allpred[arm+"_stage"]==2)
                if arm=="mono":
                    def score(name):
                        return exp.fuse(z["scores_"+name],w)
                    r,e,j,l=(score(k) for k in ("real","mono_early","mono_joint","mono_late"))
                    gapdata=dict(real_early_mid_gap=r[:,0]-r[:,1],early_aug_early_mid_gap=e[:,0]-e[:,1],
                                 late_only_late_gap=l[:,2]-l[:,:2].max(1),joint_late_gap=j[:,2]-j[:,:2].max(1))
            for name,pred in allpred.items():
                arm,rule=name.split("_",1) if name!="real" else ("real","real")
                metrics.append(dict(held=held,seed=seed,arm=arm,rule=rule,**summarize(truth,pred)))
            for a,b in comparisons():
                pa,pb=allpred[a],allpred[b]
                for k,mask in [("all",np.ones(len(te),bool))]+[(c,truth==i) for i,c in enumerate(CLASS_NAMES)]:
                    changes.append(dict(held=held,seed=seed,ref=a,model=b,stage=k,n=int(mask.sum()),
                        changed=int(((pa!=pb)&mask).sum()),corrected=int(((pa!=truth)&(pb==truth)&mask).sum()),
                        introduced=int(((pa==truth)&(pb!=truth)&mask).sum())))
            files.append(pd.DataFrame(dict(held=held,seed=seed,row=te,file=records.file.to_numpy()[te],truth=truth,
                                           **allpred,**gapdata)))
    d=pd.DataFrame(metrics)
    cols=[c for c in d.columns if c not in ("held","seed","arm","rule")]
    bytool=d.groupby(["arm","rule","held"],sort=False,as_index=False)[cols].mean()
    overall=bytool.groupby(["arm","rule"],sort=False,as_index=False)[cols].mean()
    byseed=d.groupby(["arm","rule","seed"],sort=False,as_index=False)[cols].mean()
    ref=pd.read_csv(FIX/"总体效果.csv").set_index("method")
    for arm,method in (("real","old_E"),("wear","guard_wear"),("single","guard_single"),("two","guard_two"),("mono","guard_H")):
        a=overall[(overall.arm==arm)&(overall.rule==("real" if arm=="real" else "late"))].iloc[0]
        np.testing.assert_allclose(a[["acc","macro","early_recall","late_recall"]].to_numpy(float),
                                   ref.loc[method,["acc","macro","early","late"]].to_numpy(float),atol=1e-6,rtol=0)
    allfiles=pd.concat(files,ignore_index=True)
    assert len(allfiles)==8352 and allfiles.file.nunique()==2784 and not allfiles.duplicated(["seed","file"]).any()
    for frame,name in ((d,"逐刀逐种子.csv"),(bytool,"逐刀效果.csv"),(overall,"总体效果.csv"),(byseed,"逐种子效果.csv"),
                       (pd.DataFrame(changes),"配对改判数.csv"),(pd.DataFrame(quality),"早期生成质量.csv"),
                       (pd.DataFrame(source_info),"早期拟合与供体覆盖.csv"),(pd.DataFrame(endpoint_info),"实际增强端点.csv")):
        csv(frame,name)
    allfiles.to_csv(HERE/"同一文件预测与间隔.csv.gz",index=False,encoding="utf-8-sig",compression="gzip")
    old.write_json(OUT/"scoring.json",dict(folds=3,seeds=list(SEEDS),real_files=2784,paired_observations=8352,
        matched_original=True,source_stage_endpoints_checked=True,independent_macro_f1_check=True,
        protocol=signature,new_early_gan_fits=int(sum(row["arm"] in ("single","two","mono") for row in quality))))
    print(overall[overall.rule.isin(["real","late","strict","stage","matched_stage"])][
        ["arm","rule","acc","macro","early_recall","middle_recall","late_recall"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
