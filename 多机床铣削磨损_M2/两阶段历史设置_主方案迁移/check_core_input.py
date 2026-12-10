"""Isolate the information given to the core residual while retaining the original joint spectral loss."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_transfer import HERE, OUT, bd, paired, protected_readout
from score_transfer import metrics, save_csv, aggregate

ARMS=("interpolated_mu","first_stage_mu")
original_output=paired.normalized_output


def masked_core(use_generated):
    def forward(net, inputs, noise, triplet, serial):
        x, spec, u, mu = inputs
        # The spectral coordinates still see every original input. The same network is used for both outputs.
        spectrum = original_output(net,inputs,noise,triplet,serial)[:,30:]
        signal = mu if use_generated else x[:,:3]
        padded = torch.cat((signal, torch.zeros_like(x[:,3:]), torch.zeros_like(spec),
                            torch.zeros_like(u), torch.zeros_like(mu), torch.zeros_like(noise)), dim=1)
        core = x[:,3:] + triplet.limit[:30]*net(padded)[:,:30].tanh()
        return torch.cat((core,spectrum), dim=1)
    return forward


def fit(held):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        meta,process=bd.metadata()
        base,_,plan=bd.audit.fold(held)
        banks,draws=bd.fold_banks(base,meta,process,held)
        triplets=[paired.Triplets(b,bd.audit.data(bd.PREV/"results"/f"source_spectrum_T{b.tool}.npz")) for b in banks]
        _,keys,_=bd.local.exp.params(held)
        for seed in bd.SEEDS:
            path=OUT/f"T{held}_s{seed}.npz"
            pre=bd.audit.data(path)
            side=bd.audit.data(bd.CAL/"results"/f"fit_T{held}_s0.npz")["side"]
            ref=pre["ref_serial_on"]
            arrays,logs={},[]
            for arm in ARMS:
                fake,spectra=[],[]
                for bank,draw,trip in zip(banks,draws,triplets):
                    use=plan["donor"]==bank.tool
                    if (held,seed,bank.tool,arm)==(4,42,5,ARMS[0]):
                        check,sp,_,_=paired.fit_head(trip,draw,ref[use,:3],seed,True)
                        np.testing.assert_array_equal(check,pre["candidate_serial_on"][use])
                        np.testing.assert_array_equal(sp,pre["spectrum_serial_on"][use])
                    with patch.object(paired,"normalized_output",masked_core(arm=="first_stage_mu")):
                        f,sp,_,log=paired.fit_head(trip,draw,ref[use,:3],seed,True)
                    fake.append(f)
                    spectra.append(sp)
                    logs.append(dict(arm=arm,**log))
                candidate=np.vstack(fake)
                final,step,pred=protected_readout(base["source_x"],base["target_x"],base["source_y"],keys,
                                                 float(base["w"]),side,banks,plan,ref,candidate)
                for label,value in pred.items():
                    arrays[label+"_"+arm]=value
                arrays.update({f"candidate_{arm}":candidate,f"final_{arm}":final,f"step_{arm}":step,
                               f"spectrum_{arm}":np.vstack(spectra)})
                np.testing.assert_array_equal(pred["current_base"],pre["current_base_serial_on"])
            bd.save_arrays(OUT/f"mask_T{held}_s{seed}.npz",arrays,dict(held=held,seed=seed,training=logs,
                           prior_sha256=bd.digest(path),code=bd.digest(Path(__file__))))
            print(f"T{held}, seed {seed}: two matched input restrictions fitted.",flush=True)


def score():
    import json
    meta,process=bd.metadata()
    rows,details=[],[]
    for held in (4,5,6):
        b,_,plan=bd.audit.fold(held)
        te=b["te"]
        y=meta.stage_code.to_numpy()[te]
        real=b["target_x"][y==2]
        files=te[y==2]
        physical,scale=bd.audit.conditions(plan,meta,process)
        qdist=np.linalg.norm((physical[:,None]-process[files][None])/scale[:,None],axis=2)
        wd=abs(plan["wear"][:,None]-meta.wear.to_numpy()[files][None])
        eligible=(qdist<=1.5)&(wd<=5.)
        assert eligible.any(1).all() and eligible.any(0).all()
        matched=np.array([np.lexsort((files,q,np.where(ok,delta,np.inf)))[0] for ok,q,delta in zip(eligible,qdist,wd)])
        for seed in bd.SEEDS:
            path=OUT/f"mask_T{held}_s{seed}.npz"
            main_path=OUT/f"T{held}_s{seed}.npz"
            info=json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            assert info["code"]==bd.digest(Path(__file__)) and info["prior_sha256"]==bd.digest(main_path)
            z=bd.audit.data(path)
            main=bd.audit.data(main_path)
            for stage in ("candidate","final"):
                for arm,values in (("serial_on",main),*((a,z) for a in ARMS)):
                    f=values[stage+"_"+arm]
                    np.testing.assert_array_equal(f[:,:3],main["ref_serial_on"][:,:3])
                    q=bd.previous_metrics.feature_metrics(plan,eligible,matched,real,f)
                    p=values["current_"+stage+"_"+arm]
                    baseline=main["current_"+stage+"_serial_on"]
                    rows.append(dict(held=held,seed=seed,arm=arm,stage=stage,**metrics(y,p),**q,
                                     changed_vs_rich=int((p!=baseline).sum())))
                p=z[f"current_{stage}_interpolated_mu"]
                q=z[f"current_{stage}_first_stage_mu"]
                details.append(dict(held=held,seed=seed,stage=stage,changed=int((p!=q).sum()),
                                    fixed=int(((p!=y)&(q==y)).sum()),harmed=int(((p==y)&(q!=y)).sum())))
    df=pd.DataFrame(rows)
    cols=["acc","macro","early","late","late_f1","matched_core","core_closer","generated_to_real","real_to_generated"]
    avg,_=aggregate(df,["stage","arm"],cols)
    save_csv("仅更改核心输入_逐刀逐种子.csv",df)
    avg=avg.merge(df.groupby(["stage","arm"]).changed_vs_rich.sum().reset_index(),on=["stage","arm"],validate="one_to_one")
    save_csv("仅更改核心输入_三刀等权.csv",avg)
    save_csv("仅更改核心输入_配对改判.csv",details)
    print(avg[["stage","arm","acc","macro","matched_core","core_closer","changed_vs_rich"]].to_string(index=False))
    print(pd.DataFrame(details).groupby("stage")[["changed","fixed","harmed"]].sum().to_string())


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(fit,(4,5,6)))
    with threadpool_limits(limits=1):
        score()
