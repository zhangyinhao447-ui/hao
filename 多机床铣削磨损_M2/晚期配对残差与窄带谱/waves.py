"""Held-out waveform audit. Wear and operating conditions select pairs only for offline scoring."""
import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiment import HERE, OUT, PRIOR, audit, rec, metadata, save_arrays, digest
from spectral import describe, render


def acf(wave):
    x=wave-wave.mean(axis=1,keepdims=True)
    corr=np.fft.irfft(abs(np.fft.rfft(x,n=2*rec.N))**2,n=2*rec.N)
    return corr[:,1:251]/corr[:,[0]]


def evaluate(ref,wave,arm,ctx,closure):
    metrics=audit.wave_metrics(ref,wave,arm,ctx,closure)
    error=np.sqrt(((acf(ref)-acf(wave))**2).mean(axis=1))
    for j,row in enumerate(metrics):
        row["acf_rmse"]=error[j]
        row["abs_peak_db"]=abs(20*np.log10(max(row["peak_retained"],1e-14)))
    return metrics


def render_and_reencode(vector,side,dictionary,state,seed,source):
    initial,bins=render(side,dictionary["centers"],dictionary["phase"],seed)
    final,encoded,_=rec.reconstruct(vector,state,source=source,waveform_prior=initial,line_bins=bins)
    np.testing.assert_allclose(encoded[:3],vector[:3],rtol=1e-8,atol=1e-8)
    return final,float(np.mean((encoded[3:]-vector[3:])**2)**.5)


def run(held):
    meta,process=metadata()
    base,state,plan=audit.fold(held)
    path=OUT/f"comparison_T{held}_s42.npz"
    fit=audit.data(path)
    physical,scale=audit.conditions(plan,meta,process)
    dictionaries={int(d):audit.data(OUT/f"source_spectrum_T{d}.npz") for d in np.unique(plan["donor"])}
    assert held not in dictionaries
    late=meta[(meta.tool==held)&(meta.stage_code==2)].sort_values("run")
    original=pd.read_csv(PRIOR/"三把刀实测自重构_逐文件逐轴.csv")
    all_metrics=[]
    for fraction in (.1,.3,.5,.7,.9):
        row=late.iloc[int(fraction*len(late))]
        qdist=np.linalg.norm((physical-process[int(row.signal_row)])/scale,axis=1)
        dw=abs(plan["wear"]-row.wear)
        match=np.flatnonzero((qdist<=1.5)&(dw<=5.))
        if not len(match):
            raise ValueError(f"No comparable plan for {row.file}")
        i=match[np.lexsort((match,qdist[match],dw[match]))[0]]
        donor=int(plan["donor"][i])
        dic=dictionaries[donor]
        phase_seed=1701+int(i)+held*1000
        ctx=dict(tool=held,donor=donor,file=row.file,fraction=fraction,plan=int(i),qdist=qdist[i],
                 target_wear=float(row.wear),plan_wear=float(plan["wear"][i]),gan_seed=42,phase_seed=phase_seed)
        # Synthesis uses source-only inputs. The target waveform is opened after all these arms are reconstructed.
        waves={}
        for key,vector in (("old_smooth",fit["features_mono"][i]),("new_smooth",fit["features_revised"][i])):
            waves[key]=audit.invert(vector,state)
        for key,vec,spec in (("pure_spectral","features_wear","spec_anchor"),
                             ("new_core_interpolated_spectrum","features_revised","spec_anchor"),
                             ("parallel_spectral","features_parallel","spec_parallel"),
                             ("new_spectral","features_revised","spec_revised")):
            waves[key]=render_and_reencode(fit[vec][i],fit[spec][i],dic,state,phase_seed,True)
        tid=np.flatnonzero(base["te"]==int(row.signal_row)).item()
        true_vec=base["target_x"][tid]
        _,reference,_=rec.load_reference(row,state,true_vec)
        # Self-codec arms quantify information retention; neither reference descriptor is provided to synthesis arms.
        true_side,_=describe(reference,dic["centers"])
        waves["self_new"]=render_and_reencode(true_vec,true_side,dic,state,phase_seed,False)
        waves["self_old"]=audit.invert(true_vec,state,source=False)
        ref_metrics=evaluate(reference,reference,"measured",ctx,np.nan)
        all_metrics.extend(ref_metrics)
        for key,(wave,err) in waves.items():
            metrics=evaluate(reference,wave,key,ctx,err)
            all_metrics.extend(metrics)
            if key=="self_old":
                old=original[original.file==row.file].set_index("axis")
                np.testing.assert_allclose([r["output_at_true_peak_N"] for r in metrics],
                    old.loc[list("XYZ"),"output_at_true_peak_N"],rtol=1e-7,atol=1e-5)
        if held==5 and fraction==.5:
            assert i==92
            with np.load(rec.HERE/"同一对样本与作图数据.npz") as z:
                np.testing.assert_allclose(waves["old_smooth"][0],z["feature_reconstruction_N"],rtol=1e-7,atol=1e-5)
                np.testing.assert_array_equal(reference,z["measured_N"])
            save_arrays(OUT/"T5原图同位置新旧波形.npz",dict(measured=reference,**{k:v[0] for k,v in waves.items()}),
                        dict(**ctx,classification_archive=digest(path),decoder=digest(HERE/"waves.py"),
                             inverse=digest(rec.HERE/"reconstruct.py"),spectral_dictionary=digest(OUT/f"source_spectrum_T{donor}.npz")))
        print(f"T{held}, position {fraction:.1f}, source T{donor}, all waveform controls verified",flush=True)
    pd.DataFrame(all_metrics).to_csv(OUT/f"wave_T{held}.csv",index=False,encoding="utf-8-sig",float_format="%.10g")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=(4,5,6))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(p.parse_args().held)
