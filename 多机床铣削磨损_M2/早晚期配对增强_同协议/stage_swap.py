"""Cross the two archived early and late feature sources without changing intervals or readout."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_stages import BASE_FILE,SEEDS,previous_files,decide
from score_stages import csv,summarize
from stage_bank import OUT,exp,old,verified

ARMS=("wear","mono")


def fit(held):
    paths=previous_files(held)
    with np.load(paths["E"]) as original:
        x,v,y=original["source_x"],original["target_x"],original["source_y"]
        tr,te,w=original["tr"],original["te"],float(original["w"])
    _,keys,_=exp.params(held)
    out=dict(tr=tr,te=te)
    det=OUT/f"fit_T{held}_s0.npz"
    deps={"early_interpolation":verified(det)["sha256"],"late_interpolation":verified(paths["F"])["sha256"],
          "late_gan":verified(paths["H"])["sha256"],"E":verified(paths["E"])["sha256"]}
    with np.load(det) as pure,np.load(paths["F"]) as old_wear,np.load(paths["H"]) as old_mono:
        for seed in SEEDS:
            src=OUT/f"fit_T{held}_s{seed}.npz"
            deps[str(seed)]=verified(src)["sha256"]
            with np.load(src) as gan:
                for e in ARMS:
                    early=pure if e=="wear" else gan
                    ef=early["early_features_"+e]
                    side=early[f"scores_{e}_early"]
                    for l in ARMS:
                        lf=old_wear["samples_wear"] if l=="wear" else old_mono[f"samples_mono_{seed}"]
                        if e==l:
                            gate=early[f"scores_{e}_joint"]
                        else:
                            labels=np.r_[y,np.zeros(len(ef),int),np.full(len(lf),2,int)]
                            gate=exp.readout(np.vstack((x,ef,lf)),v,labels,keys)
                        tag=f"{e}_{l}_{seed}"
                        out["scores_"+tag]=gate
                        pred=decide(gate,side,w)
                        out["pred_"+tag]=pred
                        if e==l:
                            np.testing.assert_array_equal(pred,early[f"pred_{e}_stage"])
    path=OUT/f"swap_T{held}.npz"
    old.save_arrays(path,out)
    old.write_json(path.with_suffix(".json"),dict(sha256=old.base.digest(path),dependencies=deps))


def score():
    meta=pd.read_csv(BASE_FILE)
    metrics,paired=[],[]
    for held in (4,5,6):
        path=OUT/f"swap_T{held}.npz"
        verified(path)
        with np.load(path) as z:
            truth=meta.stage_code.to_numpy()[z["te"]]
            for seed in SEEDS:
                for e in ARMS:
                    for l in ARMS:
                        pred=z[f"pred_{e}_{l}_{seed}"]
                        metrics.append(dict(held=held,seed=seed,early=e,late=l,**summarize(truth,pred)))
                for a,b in (("wear_wear","mono_wear"),("wear_wear","wear_mono"),
                            ("mono_wear","mono_mono"),("wear_mono","mono_mono")):
                    pa,pb=z[f"pred_{a}_{seed}"],z[f"pred_{b}_{seed}"]
                    paired.append(dict(held=held,seed=seed,reference=a,arm=b,changes=int((pa!=pb).sum()),
                        corrected=int(((pa!=truth)&(pb==truth)).sum()),introduced=int(((pa==truth)&(pb!=truth)).sum())))
    frame=pd.DataFrame(metrics)
    csv(frame,"早晚期交叉替换逐刀逐种子.csv")
    cols=[c for c in frame if c not in ("held","seed","early","late")]
    out=frame.groupby(["early","late","held"])[cols].mean().groupby(["early","late"]).mean().reset_index()
    csv(out,"早晚期交叉替换总体效果.csv")
    csv(pd.DataFrame(paired),"早晚期交叉替换配对改判数.csv")
    print(out[["early","late","acc","macro","early_recall","middle_recall","late_recall"]].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for held in (4,5,6):
            fit(held)
        score()
