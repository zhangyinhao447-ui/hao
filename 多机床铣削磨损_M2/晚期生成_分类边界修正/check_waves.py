"""Reconstruct every protected waveform at the original 15 evaluation positions."""
import argparse
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from boundary import HERE, PREV, OUT, FOLDS, audit, metadata, digest, save_arrays, table
from experiment import rec
from waves import render_and_reencode, evaluate


def run(held):
    meta,_=metadata()
    b,state,plan=audit.fold(held)
    path=OUT/f"boundary_T{held}_s42.npz"
    z=audit.data(path)
    previous=audit.data(PREV/"results"/f"comparison_T{held}_s42.npz")
    np.testing.assert_array_equal(z["spec_protected"],previous["spec_revised"])
    previous_metrics=pd.read_csv(PREV/"results"/f"wave_T{held}.csv")
    late=meta[(meta.tool==held)&(meta.stage_code==2)].sort_values("run")
    cases=previous_metrics.query("arm=='measured' and axis=='Y'").sort_values("fraction")
    records=[]
    for c in cases.itertuples():
        row=late.iloc[int(c.fraction*len(late))]
        assert row.file==c.file and c.donor==plan["donor"][c.plan] and c.donor!=held
        dictionary=audit.data(PREV/"results"/f"source_spectrum_T{c.donor}.npz")
        wave,err=render_and_reencode(z["features_protected"][c.plan],z["spec_protected"][c.plan],
                                    dictionary,state,c.phase_seed,True)
        ix=np.flatnonzero(b["te"]==row.signal_row).item()
        _,ref,_=rec.load_reference(row,state,b["target_x"][ix])
        ctx=dict(tool=held,file=row.file,plan=c.plan,donor=c.donor,fraction=c.fraction,phase_seed=c.phase_seed,gan_seed=42)
        records.extend(evaluate(ref,wave,"protected",ctx,err))
        if held==5 and c.fraction==.5:
            assert c.plan==92
            save_arrays(OUT/"T5同一531Hz样本.npz",dict(measured=ref,protected=wave),dict(**ctx,features_sha256=digest(path)))
    assert len(records)==15
    pd.DataFrame(records).to_csv(OUT/f"wave_T{held}.csv",index=False,encoding="utf-8-sig",float_format="%.11g")
    print(f"T{held}: recomputed 5 waveforms, 15 axes.",flush=True)


def summarize():
    prev=pd.read_csv(PREV/"波形_逐文件逐方向.csv")
    new=pd.concat([pd.read_csv(OUT/f"wave_T{t}.csv") for t in FOLDS],ignore_index=True)
    assert new.file.nunique()==15 and len(new)==45
    keys=["tool","file","plan","axis","phase_seed"]
    prec=prev[prev.arm=="new_spectral"].set_index(keys).sort_index()
    final=new.set_index(keys).sort_index()
    assert prec.index.equals(final.index)
    np.testing.assert_allclose(prec.true_peak_N,final.true_peak_N,atol=1e-6)
    df=pd.concat([prev[prev.arm.isin(["old_smooth","pure_spectral","new_spectral"])],new],ignore_index=True)
    med=df.groupby("arm").agg(spectrum_cosine=("amplitude_cosine","median"),peak_db=("abs_peak_db","median"),
                              acf_error=("acf_rmse","median"),peak_hits=("same_bin_1","sum"),
                              axes=("axis","size"),max_core_rmse=("core_rmse","max"))
    table("波形_复核逐轴.csv",new)
    table("波形_同位置对照.csv",med.reset_index())
    print(med.round(6).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("4","5","6","summary"))
    part=p.parse_args().part
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if part=="summary":
            summarize()
        else:
            run(int(part))
