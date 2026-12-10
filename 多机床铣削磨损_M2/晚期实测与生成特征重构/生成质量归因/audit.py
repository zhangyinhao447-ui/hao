"""Offline quality controls for the archived M2 late-stage generators and waveform figure."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import reconstruct as rec

STATE_KEYS = ("relative_scale", "tensor_center", "channel_scale", "mean_center", "mean_scale",
              "core_center", "core_scale", "M1", "U1", "M2", "U2", "M3", "U3")
FREQ = np.fft.rfftfreq(rec.N, 1/rec.FS)
DISPLAY = np.flatnonzero((FREQ > 0) & (FREQ <= rec.FREQ_MAX))
HIGH = (FREQ >= 3000) & (FREQ <= 6000)
BRANCH_WEIGHTS = np.r_[np.full(3, 1/np.sqrt(6)), np.full(30, 1/np.sqrt(60))]
SEEDS = (42, 2026, 3407)


def data(path):
    rec.verified_archive(path)
    with np.load(path) as saved:
        return {key: saved[key] for key in saved}


def fold(held):
    root = rec.TRANSFER / "results"
    base = data(root / f"baseline_T{held}.npz")
    return base, {k: base[k] for k in STATE_KEYS}, data(root / f"F_T{held}.npz")


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT/name, index=False, float_format="%.10g", encoding="utf-8-sig")


def conditions(plan, meta, process):
    mix = plan["time_fraction"][:, None]
    physical = (1-mix)*process[plan["left"]] + mix*process[plan["right"]]
    scale = np.zeros_like(physical)
    for tool in np.unique(plan["donor"]):
        rows = meta.index[(meta.tool == tool) & (meta.stage_code == 2)]
        q = process[rows]
        center = np.median(q, axis=0)
        lower = [rec.Q_FLOORS[0], rec.Q_FLOORS[1]*center[1]]
        selected = plan["donor"] == tool
        scale[selected] = np.maximum(np.quantile(q,.75,axis=0)-np.quantile(q,.25,axis=0), lower)
        np.testing.assert_allclose((physical[selected]-center)/scale[selected], plan["cond"][selected,:2], atol=1e-8)
    return physical, scale


def interior_refs(plan, meta, process, scale):
    """Measured source neighbors selected without looking at generated or measured signal features."""
    actual_time = meta.cumulated_tool_contact_time.to_numpy()
    chosen = []
    for i, (left, right, donor) in enumerate(zip(plan["left"],plan["right"],plan["donor"])):
        candidates = np.flatnonzero((meta.tool == donor) & (meta.stage_code == 2) &
                                    (actual_time > actual_time[left]) & (actual_time < actual_time[right]))
        frac = (actual_time[candidates]-actual_time[left])/(actual_time[right]-actual_time[left])
        to_left = np.linalg.norm((process[candidates]-process[left])/scale[i], axis=1)
        to_right = np.linalg.norm((process[candidates]-process[right])/scale[i], axis=1)
        valid = candidates[(frac >= .2) & (frac <= .8) & (to_left <= 1.5) & (to_right <= 1.5)]
        assert len(valid)
        chosen.append(valid[np.argmin(np.abs(actual_time[valid]-plan["time"][i]))])
    return np.asarray(chosen)


def source_record(row, state, goal):
    path = rec.prep.DATA / row.file
    raw = path.read_bytes()
    import hashlib
    assert hashlib.sha256(raw).hexdigest() == row.sha256
    cut = slice(int(row.start_sample), int(row.stop_sample_exclusive))
    wave = np.stack([rec.prep.published_vector(raw, "force_sensor_"+a)[cut] for a in "xyz"])
    desc, mu = rec.descriptors(wave.astype("float32").astype(float))
    vec = rec.shared.encode_raw(desc.astype("float32")[None], mu.astype("float32")[None], state, source=True)[0]
    np.testing.assert_allclose(vec, goal, atol=1e-4, rtol=1e-4)
    return wave


def wave_metrics(ref, wave, label, context, closure=np.nan):
    ar, aw = rec.amplitude_spectrum(ref), rec.amplitude_spectrum(wave)
    rows = []
    for i, axis in enumerate("XYZ"):
        a, b = ar[i], aw[i]
        peak = DISPLAY[np.argmax(a[DISPLAY])]
        new_peak = DISPLAY[np.argmax(b[DISPLAY])]
        rows.append(dict(**context, arm=label, axis=axis, true_peak_Hz=FREQ[peak], true_peak_N=a[peak],
                         output_at_true_peak_N=b[peak], peak_retained=b[peak]/a[peak], own_peak_Hz=FREQ[new_peak],
                         own_peak_N=b[new_peak], same_bin_1=int(abs(peak-new_peak) <= 1),
                         high_median_N=np.median(b[HIGH]), high_power_fraction=np.sum(b[HIGH]**2)/np.sum(b[DISPLAY]**2),
                         fluctuation_rms_N=wave[i].std(), zero_lag_corr=np.corrcoef(ref[i],wave[i])[0,1],
                         amplitude_cosine=np.dot(a[DISPLAY],b[DISPLAY]) /
                             (np.linalg.norm(a[DISPLAY])*np.linalg.norm(b[DISPLAY])),
                         core_rmse=closure))
    return rows


def invert(x, state, **kwargs):
    wave, encoded, _ = rec.reconstruct(x, state, **kwargs)
    error = float(np.sqrt(np.mean((x[3:]-encoded[3:])**2)))
    return wave, error


def focal(meta, process):
    held = 5
    base, state, plan = fold(held)
    row, i, _, _ = rec.select_pair(meta, plan, base["tr"])
    assert i == 92
    true_vec = base["target_x"][np.flatnonzero(base["te"]==row.signal_row).item()]
    _, true, _ = rec.load_reference(row, state, true_vec)
    current = data(rec.FITS / "fit_T5_s42.npz")
    gan = current["features_mono"][i]
    with np.load(rec.HERE/"同一对样本与作图数据.npz") as previous:
        np.testing.assert_array_equal(gan,previous["gan_vector"])
        np.testing.assert_array_equal(true,previous["measured_N"])
        original_red = previous["feature_reconstruction_N"]
    _, scale = conditions(plan, meta, process)
    donor_id = interior_refs(plan,meta,process,scale)[i]
    donor_row = meta.iloc[donor_id]
    donor_vec = base["source_x"][np.flatnonzero(base["tr"]==donor_id).item()]
    donor = source_record(donor_row, state, donor_vec)
    waves = {"T5_measured": (true,np.nan), "T5_self": invert(true_vec,state,source=False),
             "T4_measured": (donor,np.nan), "T4_self": invert(donor_vec,state),
             "interpolation": invert(plan["wear_x"][i],state), "single": invert(current["features_single"][i], state),
             "two_mono": invert(gan,state),
             "two_mono_with_T4_magnitude": invert(gan,state,magnitude_prior=abs(np.fft.rfft(donor-donor.mean(axis=1,keepdims=True))))}
    # The exact published image used the same float64 FFT and deterministic inversion.
    np.testing.assert_allclose(waves["two_mono"][0],original_red, rtol=1e-7, atol=1e-5)
    context = dict(reference=row.file, donor_file=donor_row.file, plan=i, target_VB=row.wear,
                   donor_VB=donor_row.wear, plan_VB=plan["wear"][i])
    result = []
    for label, (wave,err) in waves.items():
        result.extend(wave_metrics(true,wave,label,context,err))
    save("原图同一样本_逐轴对照.csv",result)
    np.savez_compressed(OUT/"原图受控对照波形.npz", **{key:value[0] for key,value in waves.items()})
    print(pd.DataFrame(result).query("axis == 'Y'")[["arm","own_peak_Hz","own_peak_N","output_at_true_peak_N","high_median_N","core_rmse"]].to_string(index=False), flush=True)


def envelope_controls(true, tensor, projected, context):
    """Compare magnitude shape only. Match 0--Nyquist non-DC spectral energy for all envelopes."""
    windowed = (true-true.mean(axis=1,keepdims=True))*np.hanning(rec.N)
    spectrum = abs(np.fft.rfft(windowed))
    power = spectrum**2
    floor = np.maximum(power.mean(axis=1,keepdims=True)*1e-8, 1e-12)
    cep = np.fft.irfft(np.log(np.maximum(power, floor)), n=rec.N)
    np.testing.assert_allclose(tensor[:,1:65,-1],cep[:,1:65], atol=1e-6,rtol=1e-6)
    phase = np.random.default_rng(rec.PHASE_SEED).uniform(-np.pi,np.pi,spectrum.shape)
    phase[:,[0,-1]]=np.angle(np.fft.rfft(windowed))[:,[0,-1]]
    randomized = np.fft.irfft(spectrum*np.exp(1j*phase),n=rec.N)
    np.testing.assert_allclose(abs(np.fft.rfft(randomized)),spectrum,rtol=1e-9,atol=1e-8)
    result=[]
    for title, coeffs in (("all_cepstral_terms",cep),("first_64",tensor[:,1:65,-1]),
                          ("after_Tucker_projection",projected[:,1:65,-1])):
        if coeffs.shape[1] != rec.N:
            full=np.zeros_like(cep)
            full[:,1:65]=coeffs
            full[:,-64:]=coeffs[:,::-1]
        else:
            full=coeffs
        logspec=np.fft.rfft(full).real*.5
        shape=np.exp(logspec-logspec.max(axis=1,keepdims=True))
        shape*=np.linalg.norm(spectrum[:,1:],axis=1,keepdims=True)/np.linalg.norm(shape[:,1:],axis=1,keepdims=True)
        for j,axis in enumerate("XYZ"):
            peak=DISPLAY[np.argmax(spectrum[j,DISPLAY])]
            result.append(dict(**context,axis=axis,model=title, peak_retained=shape[j,peak]/spectrum[j,peak],
                               phase_only_zero_lag_corr=np.corrcoef(windowed[j],randomized[j])[0,1]))
    return result


def roundtrips(meta):
    metrics, envelopes = [], []
    for held in (4,5,6):
        base,state,_ = fold(held)
        late=meta[(meta.tool==held)&(meta.stage_code==2)].sort_values("run")
        for fraction in (.1,.3,.5,.7,.9):
            row=late.iloc[int(len(late)*fraction)]
            vec=base["target_x"][np.flatnonzero(base["te"]==row.signal_row).item()]
            _,true,_=rec.load_reference(row,state,vec)
            new,err=invert(vec,state,source=False)
            context=dict(tool=held,file=row.file,fraction=fraction,wear=row.wear)
            metrics.extend(wave_metrics(true,new,"real_self",context,err))
            tensor,_=rec.descriptors(true)
            projected,_=rec.projection_inverse(vec,state,[state[f"U{k}"] for k in (1,2,3)],source=False)
            envelopes.extend(envelope_controls(true,tensor,projected,context))
    save("三把刀实测自重构_逐文件逐轴.csv",metrics)
    save("实测频谱包络_逐步对照.csv",envelopes)
    frame=pd.DataFrame(metrics)
    print(frame[["peak_retained","same_bin_1","zero_lag_corr","core_rmse"]].agg(["median","mean","max"]).to_string(),flush=True)
    print(pd.DataFrame(envelopes).groupby("model").peak_retained.median().to_string(),flush=True)


def feature_quality(meta,process):
    results, counts, residuals = [], [], []
    for held in (4,5,6):
        base,_,plan=fold(held)
        tr,te=base["tr"],base["te"]
        late=meta.stage_code.to_numpy()[te]==2
        real=base["target_x"][late]
        rows=te[late]
        anchor=plan["wear_x"]
        physical,scale=conditions(plan,meta,process)
        source_ids=interior_refs(plan,meta,process,scale)
        source=base["source_x"][pd.Index(tr).get_indexer(source_ids)]
        assert np.all(np.isin(source_ids,tr)) and np.all(np.isin(plan["donor"],meta.tool.to_numpy()[tr]))
        qdist=np.linalg.norm((physical[:,None]-process[rows][None])/scale[:,None],axis=2)
        wdist=abs(plan["wear"][:,None]-meta.wear.to_numpy()[rows][None])
        fits={seed:data(rec.FITS/f"fit_T{held}_s{seed}.npz") for seed in SEEDS}
        for tolerance in (2.5,5.,10.):
            allowed=(qdist<=1.5)&(wdist<=tolerance)
            with_match=allowed.any(axis=1)
            covered=allowed.any(axis=0)
            # Preselect reference by published wear, processing conditions, record index (feature independent).
            chosen=np.array([np.lexsort((rows,qdist[i],np.where(allowed[i],wdist[i],np.inf)))[0]
                             for i in np.flatnonzero(with_match)])
            assert allowed[np.flatnonzero(with_match),chosen].all()
            counts.append(dict(tool=held,tolerance_um=tolerance,plans=len(anchor),eligible_plans=with_match.sum(),
                               late_count=len(real),eligible_real=covered.sum(),distinct_chosen=len(np.unique(chosen))))
            for seed in SEEDS:
                fit=fits[seed]
                branches={"interpolation":anchor,"single":fit["features_single"],"two":fit["features_two"],
                          "two_mono":fit["features_mono"],"source_real_neighbor":source}
                for arm,x in branches.items():
                    distance=cdist(x*BRANCH_WEIGHTS,real*BRANCH_WEIGHTS)
                    bounded=np.where(allowed,distance,np.inf)
                    paired=x[with_match]-real[chosen]
                    mu=np.sqrt(np.mean(paired[:,:3]**2,axis=1))
                    core=np.sqrt(np.mean(paired[:,3:]**2,axis=1))
                    results.append(dict(tool=held,seed=seed,arm=arm,tolerance_um=tolerance,
                        generated_to_real=bounded.min(axis=1)[with_match].mean(),
                        real_to_generated=bounded.min(axis=0)[covered].mean(),
                        matched_mu=mu.mean(),matched_core=core.mean(),
                        matched_joint=np.sqrt((mu**2+core**2)/2).mean(),
                        source_interior=np.linalg.norm((x-source)*BRANCH_WEIGHTS,axis=1).mean(),
                        from_anchor=np.linalg.norm((x-anchor)*BRANCH_WEIGHTS,axis=1).mean()))
                    if tolerance==5 and arm=="two_mono":
                        for ref_name, comparator in (("target_matched",real[chosen]),("source_interior",source[with_match])):
                            for block,sub in (("global",slice(0,3)),("core",slice(3,33))):
                                offset=anchor[with_match,sub]-comparator[:,sub]
                                correction=(x-anchor)[with_match,sub]
                                before=np.mean(offset**2,axis=1)
                                after=np.mean((offset+correction)**2,axis=1)
                                shift2=np.mean(correction**2,axis=1)
                                cross=2*np.mean(offset*correction,axis=1)
                                np.testing.assert_allclose(after-before,shift2+cross,atol=1e-12)
                                residuals.append(dict(tool=held,seed=seed,reference=ref_name,block=block,
                                    before_mse=before.mean(),after_mse=after.mean(),delta_mse=(after-before).mean(),
                                    correction_mse=shift2.mean(),twice_cross=cross.mean(),
                                    fraction_closer=np.mean(after<before)))
    save("特征质量_逐刀逐种子.csv",results)
    save("同阶段工况磨损匹配覆盖.csv",counts)
    save("两阶段残差方向_逐刀逐种子.csv",residuals)
    cols=["generated_to_real","real_to_generated","matched_mu","matched_core","matched_joint","source_interior","from_anchor"]
    table=pd.DataFrame(results).groupby(["tolerance_um","arm","tool"])[cols].mean().groupby(["tolerance_um","arm"]).mean()
    save("特征质量_三刀等权汇总.csv",table.reset_index())
    print(pd.DataFrame(counts).query("tolerance_um==5").to_string(index=False),flush=True)
    print(table.loc[5.].round(5).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["focal","roundtrips","features","all"])
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta=pd.read_csv(rec.M2/"one_slice_per_run"/"per_tool_wear_stage_labels.csv")
    np.testing.assert_array_equal(meta.signal_row,np.arange(len(meta)))
    process=np.load(rec.M2/"全量源刀早晚期生成"/"process_conditions.npy")
    with threadpool_limits(limits=1):
        if args.mode in ("focal","all"):
            focal(meta,process)
        if args.mode in ("roundtrips","all"):
            roundtrips(meta)
        if args.mode in ("features","all"):
            feature_quality(meta,process)
