"""Offline paired comparison of the same held-out files, with independent confusion-matrix checks."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from local_reference import OUT,HERE,FIX,SEEDS,ARMS,old,verified,csv


def metrics(y,p):
    cm=confusion_matrix(y,p,labels=[0,1,2])
    f1=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    assert len(y)==cm.sum() and abs(f1.mean()-f1_score(y,p,labels=[0,1,2],average="macro"))<1e-9
    recall=100*cm.diagonal()/cm.sum(1)
    return dict(acc=100*cm.trace()/cm.sum(),macro=100*f1.mean(),correct=cm.trace(),
        early=recall[0],middle=recall[1],late=recall[2],early_precision=100*cm[0,0]/max(cm[:,0].sum(),1),
        late_precision=100*cm[2,2]/max(cm[:,2].sum(),1),early_f1=100*f1[0],late_f1=100*f1[2],
        early_correct=cm[0,0],early_mid=cm[0,1],early_late=cm[0,2],mid_early=cm[1,0],mid_late=cm[1,2],
        late_early=cm[2,0],late_mid=cm[2,1])


def main():
    meta=pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    lock=json.loads((OUT/"locked.json").read_text(encoding="utf-8"))
    rows,transitions,files=[],[],[]
    replay_max=0.; generator_fits=0
    for held in (4,5,6):
        byseed={}
        cfg=lock["folds"][str(held)]
        for s in (0,)+tuple(SEEDS):
            path=OUT/f"fit_T{held}_s{s}.npz"
            info=verified(path)
            assert info["dependencies"]["lock"]==old.base.digest(OUT/"locked.json")
            assert info["stage_counts"]==[0,0,{4:186,5:205,6:195}[held]]
            generator_fits+=sum(len(logs) for logs in info["logs"].values())
            with np.load(path) as z:
                replay_max=max([replay_max]+[float(z[k]) for k in z.files if k.startswith("fake_replay_max_")])
                byseed[s]={k:z[k] for k in z.files if k.startswith(("pred_","old_"))}
                if s==0:
                    tr,te=z["tr"],z["te"]
                    gap,votes=z["gap"],z["votes"]
                else:
                    np.testing.assert_array_equal(te,z["te"])
                    np.testing.assert_array_equal(gap,z["gap"])
            assert set(meta.tool.iloc[te])=={held} and set(meta.tool.iloc[tr])==set(cfg["sources"])
        truth=meta.stage_code.to_numpy()[te]
        for seed in SEEDS:
            models={**byseed[0],**byseed[seed]}
            f=pd.DataFrame(dict(held=held,seed=seed,row=te,file=meta.file.iloc[te].to_numpy(),
                run=meta.run.iloc[te].to_numpy(),truth=truth,reference_gap=gap,band=cfg["band"],quorum=cfg["quorum"]))
            for j,tool in enumerate(sorted(cfg["sources"])):
                f["early_votes_T"+str(tool)]=votes[:,j]
            for arm in ARMS:
                for typ in ("old","pred"):
                    key=f"{typ}_{arm}"; p=models[key]
                    f[key]=p
                    rows.append(dict(held=held,seed=seed,arm=arm,readout=typ,**metrics(truth,p)))
                np.testing.assert_array_equal(models[f"pred_{arm}"]==2,models[f"old_{arm}"]==2)
            files.append(f)
            pairs=[("old_"+m,"pred_"+m) for m in ARMS]+[("pred_"+a,"pred_"+b) for a,b in (
                   ("real","wear"),("real","single"),("real","mono"),("wear","mono"),("single","mono"),
                   ("single","two"),("two","mono"),("time","wear"))]
            for a,b in pairs:
                pa,pb=models[a],models[b]
                for k,mask in [("all",np.ones(len(truth),bool))]+[(str(i),truth==i) for i in range(3)]:
                    transitions.append(dict(held=held,seed=seed,stage=k,reference=a,method=b,
                        changes=int((mask&(pa!=pb)).sum()),corrected=int((mask&(pa!=truth)&(pb==truth)).sum()),
                        introduced=int((mask&(pa==truth)&(pb!=truth)).sum())))
    d=pd.DataFrame(rows)
    cols=[k for k in d if k not in ("held","seed","arm","readout")]
    tool=d.groupby(["arm","readout","held"],sort=False,as_index=False)[cols].mean()
    overall=tool.groupby(["arm","readout"],sort=False,as_index=False)[cols].mean()
    seedout=d.groupby(["arm","readout","seed"],sort=False,as_index=False)[cols].mean()
    prior=pd.read_csv(FIX/"总体效果.csv").set_index("method")
    for arm,method in (("real","old_E"),("wear","guard_wear"),("single","guard_single"),("two","guard_two"),("mono","guard_H")):
        row=overall[(overall.arm==arm)&(overall.readout=="old")].iloc[0]
        np.testing.assert_allclose(row[["acc","macro","early","late"]].to_numpy(float),
            prior.loc[method,["acc","macro","early","late"]].to_numpy(float),rtol=0,atol=1e-6)
    for tbl,name in ((d,"逐刀逐种子.csv"),(tool,"逐刀效果.csv"),(overall,"总体效果.csv"),(seedout,"逐种子效果.csv"),
                     (pd.DataFrame(transitions),"同文件配对改判数.csv")):
        csv(tbl,name)
    df=pd.concat(files,ignore_index=True)
    assert len(df)==8352 and df.file.nunique()==2784 and not df.duplicated(["seed","file"]).any()
    df.to_csv(HERE/"全部逐文件预测.csv.gz",index=False,encoding="utf-8-sig",compression="gzip")
    dd=df[(df.held==5)&(df.truth==0)&(df.old_mono==1)]
    assert len(dd)==72 and dd.file.nunique()==24
    assert dd.groupby("file").pred_mono.nunique().max()==1
    detail=pd.read_csv(HERE/"T5反复误判的24个文件.csv")
    extra=dd[dd.seed==SEEDS[0]][["file","pred_mono","quorum","band"]].rename(columns={"pred_mono":"revised_prediction"})
    summary=detail.merge(extra,on="file",validate="one_to_one")
    summary["within_band"]=summary.fused_gap.abs()<=summary.band
    summary["both_source_quorums"]=(summary.global_early_among_15_T4>=summary.quorum)&(summary.global_early_among_15_T6>=summary.quorum)
    csv(summary,"T5原24个文件修正结果.csv")
    assert generator_fits==54
    old.write_json(OUT/"quality.json",dict(real_files=2784,paired_rows=8352,tools=[4,5,6],seeds=list(SEEDS),
        late_gan_fits=generator_fits,early_and_middle_synthetics=0,maximum_synthetic_feature_replay_error=replay_max,
        old_scores_verified=True,late_decisions_identical_for_every_file=True,independent_macro_f1=True,source_lock=old.base.digest(OUT/"locked.json")))
    print(overall[["arm","readout","acc","macro","early","middle","late","late_f1"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
