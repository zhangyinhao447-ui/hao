"""Offline matched-label control. Labeled T5 is used here only after all operational models were locked."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from local_reference import OUT, exp, old, SEEDS, old_paths, csv


def main():
    meta,_,_=exp.data()
    paths=old_paths(5)
    _,keys,_=exp.params(5)
    with np.load(paths["E"]) as z,np.load(paths["boundary"]) as b:
        tr,te,y,x,v,w=[z[k] for k in ("tr","te","source_y","source_x","target_x","w")]
        truth=meta.stage_code.to_numpy()[te]
        wrong=(truth==0)&(b["pred_mono_42"]==1)
    assert wrong.sum()==24
    dom=meta.tool.to_numpy()[tr]
    run=meta.run.to_numpy()[te]
    folds=np.full(len(run),-1)
    for k in range(3):
        idx=np.flatnonzero(truth==k)
        idx=idx[np.argsort(run[idx])]
        for j,block in enumerate(np.array_split(idx,5)):
            folds[block]=j
    assert (folds>=0).all()
    detail=[]
    for j in range(5):
        ev=np.flatnonzero(folds==j)
        fit=np.flatnonzero(np.min(abs(run[:,None]-run[ev]),axis=1)>2)
        assert not np.intersect1d(fit,ev).size and np.min(abs(run[fit,None]-run[ev]))>=3
        counts=np.bincount(truth[fit],minlength=3)
        same=exp.fuse(exp.readout(v[fit],v[ev],truth[fit],keys),w).argmax(1)
        for seed in SEEDS:
            rng=np.random.default_rng(seed+101*j)
            for src in ("same_T5","T4","T6","T4_T6"):
                if src=="same_T5":
                    pred=same
                else:
                    chunks=[]
                    for k,n in enumerate(counts):
                        ds=[4,6] if src=="T4_T6" else [int(src[-1])]
                        quota=np.full(len(ds),n//len(ds))
                        if n%len(ds):
                            quota[(j+k)%len(ds)]+=1
                        for donor,take in zip(ds,quota):
                            ids=np.flatnonzero((dom==donor)&(y==k))
                            chunks.append(rng.choice(ids,take,replace=False))
                    train=np.sort(np.concatenate(chunks))
                    np.testing.assert_array_equal(np.bincount(y[train]),counts)
                    pred=exp.fuse(exp.readout(x[train],v[ev],y[train],keys),w).argmax(1)
                for i,p in zip(ev,pred):
                    detail.append(dict(held_block=j,seed=seed,trained_on=src,target_row=te[i],file=meta.file.iloc[te[i]],
                        truth=truth[i],old24=wrong[i],pred=p,n_early=counts[0],n_mid=counts[1],n_late=counts[2]))
    frame=pd.DataFrame(detail)
    records=[]
    for (src,seed),f in frame.groupby(["trained_on","seed"]):
        assert f.file.nunique()==928 and len(f)==928
        cm=np.bincount(3*f.truth+f.pred,minlength=9).reshape(3,3)
        records.append(dict(trained_on=src,seed=seed,accuracy=100*np.trace(cm)/cm.sum(),
            early_correct=int(cm[0,0]),old24_correct=int((f.loc[f.old24,"pred"]==0).sum()),
            early_recall=100*cm[0,0]/cm[0].sum(),middle_to_early=int(cm[1,0]),
            macro=100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))))
    summary=pd.DataFrame(records)
    csv(summary,"同刀与换刀等量分块诊断.csv")
    frame.to_csv(OUT/"blocked_diagnostic_predictions.csv.gz",compression="gzip",index=False,encoding="utf-8-sig")
    print(summary.groupby("trained_on")[["early_correct","old24_correct","early_recall","middle_to_early","macro"]].mean().round(3))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
