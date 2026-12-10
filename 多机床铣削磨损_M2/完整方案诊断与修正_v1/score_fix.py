"""Offline scoring of exactly matched real held-out files, first within tool, then across tools."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,f1_score
from pair_readout import HERE,OUT,old,exp,gen,verified,metrics,write_table


def main():
    meta,_,_=exp.data()
    rows,paired,files,training=[],[],[],[]
    labels=np.arange(3)
    for held in (4,5,6):
        base=exp.OUT/f"baseline_T{held}.npz"; fixed=OUT/f"real_T{held}.npz"
        verified(base); info=verified(fixed)
        paths={k:exp.OUT/f"{k}_T{held}.npz" for k in "FGH"}
        for p in paths.values():
            verified(p)
        fixed_boundary=OUT/f"boundary_T{held}.npz"
        boundary_info=verified(fixed_boundary)
        with np.load(fixed) as z,np.load(base) as b,np.load(paths["F"]) as f,np.load(fixed_boundary) as boundary:
            te=z["te"]; tr=z["tr"]
            np.testing.assert_array_equal(te,b["te"])
            assert len(te)==928 and len(tr)==1856 and len(set(te)&set(tr))==0 and set(meta.tool.iloc[te])=={held}
            truth=meta.stage_code.to_numpy()[te]
            for col in ("left","right","wear_fraction","donor"):
                np.testing.assert_array_equal(z[col],f[col])
            assert np.isin(z["left"],tr).all() and np.isin(z["right"],tr).all()
            assert np.all(meta.stage_code.iloc[z["left"]]==2) and np.all(meta.stage_code.iloc[z["right"]]==2)
            const={("old_"+n):b["pred_"+n] for n in "ABCDE"}
            const.update(old_wear=f["pred_wear"])
            assert boundary_info["dependencies"]["E"]==old.base.digest(base)
            np.testing.assert_array_equal(boundary["te"],te)
            real_side=(exp.fuse(b["scores_E"],float(b["w"]))[:,:2].argmax(1) if boundary_info["rule"]=="real_gap"
                       else (exp.fuse(boundary["real_normalized"],float(b["w"]))[:,0]<0).astype(int))
            protected={k[5:]:boundary[k] for k in boundary.files if k.startswith("pred_")}
            const.update({k[5:]:z[k] for k in z.files if k.startswith("pred_")})
        for seed in gen.SEEDS:
            new=OUT/f"aug_T{held}_s{seed}.npz"
            info_seed=verified(new)
            assert info_seed["dependencies"]==info["dependencies"]
            preds=dict(const)
            with np.load(new) as z,np.load(paths["G"]) as g,np.load(paths["H"]) as h:
                np.testing.assert_array_equal(te,z["te"])
                np.testing.assert_array_equal(tr,z["tr"])
                preds.update({k[5:]:z[k] for k in z.files if k.startswith("pred_")})
                preds.update(old_single=g[f"pred_single_{seed}"],old_two=g[f"pred_two_{seed}"],old_H=h[f"pred_mono_{seed}"])
            # Minimal fix, applied equally to all old arms, using already frozen measured-source models.
            for arm in ("wear","single","two","H"):
                p=preds["old_"+arm]
                name="wear" if arm=="wear" else ("mono" if arm=="H" else arm)+f"_{seed}"
                preds["guard_"+arm]=protected[name]
                np.testing.assert_array_equal(protected[name],np.where(p==2,2,real_side))
            for name,p in preds.items():
                s=metrics(truth,p)
                cm=confusion_matrix(truth,p,labels=labels)
                assert abs(s["macro"]-100*f1_score(truth,p,average="macro",labels=labels))<1e-8
                assert cm.sum()==928 and int(cm.trace())==(truth==p).sum()
                rows.append(dict(held=held,seed=seed,method=name,n=len(te),correct=int(cm.trace()),
                            n_early=int(cm[0].sum()),early_correct=int(cm[0,0]),n_late=int(cm[2].sum()),
                            late_correct=int(cm[2,2]),**s))
            for a,b in (("old_E","old_H"),("old_two","old_H"),("old_H","full"),("old_E","full"),("old_B","full"),
                        ("real","full"),("wear","full"),("single","full"),("two","full"),("legacy","full"),
                        ("B_same_offset","real"),("D_same_offset","real"),("full_unprotected","full"),("full_no_mass","full"),
                        ("guard_wear","guard_H"),("guard_single","guard_H"),("guard_two","guard_H"),("old_E","guard_H"),
                        ("guard_H","full")):
                pa,pb=preds[a],preds[b]
                ca,cb=pa==truth,pb==truth
                for k,condition in [("all",np.ones(len(te),bool))]+[(str(j),truth==j) for j in range(3)]:
                    paired.append(dict(held=held,seed=seed,stage=k,reference=a,method=b,n=int(condition.sum()),
                                       changes=int(((pa!=pb)&condition).sum()),corrected=int((~ca&cb&condition).sum()),
                                       introduced=int((ca&~cb&condition).sum())))
            files.append(pd.DataFrame(dict(held=held,seed=seed,signal_row=te,file=meta.file.iloc[te].to_numpy(),truth=truth,**preds)))
            for method,logs in info_seed["logs"].items():
                for l in logs:
                    training.append(dict(held=held,seed=seed,method=method,**l))
    df=pd.DataFrame(rows)
    cols=["acc","macro","early","middle","late","late_f1","early_correct","late_correct","early_mid","mid_early","late_mid","mid_late","correct"]
    tool=df.groupby(["method","held"])[cols].mean().reset_index()
    overall=tool.groupby("method")[cols].mean().reset_index()
    seedlevel=df.groupby(["method","seed"])[cols].mean().reset_index()
    for d,name in ((df,"逐刀逐种子.csv"),(tool,"逐刀效果.csv"),(overall,"总体效果.csv"),(seedlevel,"逐种子三刀平均.csv"),
                   (pd.DataFrame(paired),"逐阶段配对改判数.csv"),(pd.DataFrame(training),"生成器训练核验.csv")):
        write_table(d.to_dict("records"),name)
    allfiles=pd.concat(files,ignore_index=True)
    assert len(allfiles)==8352 and allfiles.file.nunique()==2784 and not allfiles.duplicated(["seed","file"]).any()
    allfiles.to_csv(HERE/"同一文件预测.csv.gz",compression="gzip",encoding="utf-8-sig",index=False)
    summ=dict(tools=[4,5,6],seeds=list(gen.SEEDS),target_files=allfiles.file.nunique(),paired_file_seed_rows=len(allfiles),
              weights="average seeds within tool, then average the three tools equally; real arms fixed",
              locked=old.base.digest(OUT/"locked.json"),ends_and_source_only_labels_checked=True,
              checksum_verification=True,macro_f1_independently_recalculated=True)
    old.write_json(OUT/"score_audit.json",summ)
    print(overall[["method","acc","macro","early","middle","late"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
