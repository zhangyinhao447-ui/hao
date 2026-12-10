"""Labelled, offline T5 audit; nothing produced here is imported by the prediction pipeline."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from local_reference import HERE,OUT,SEEDS,exp,old,verified,old_paths,fractions,fuse_gap,csv
from pair_readout import sample_weights
from m1_paired_residual_data import prep


def packet_features(force):
    a=force.T.astype(np.float32).astype(np.float64)
    center=a.mean(-1,keepdims=True)
    dev=a-center
    short=np.lib.stride_tricks.sliding_window_view(dev,prep.N_SHORT,axis=-1)[:,::prep.STEP]
    desc=np.concatenate((prep.cepstral_rows(short),prep.cepstral_rows(dev)[:,None,:]),axis=1)
    rel=np.concatenate((short.mean(-1),np.zeros_like(center)),axis=1)
    return center[:,0].astype(np.float32),np.concatenate((desc.swapaxes(1,2),rel[:,None]),axis=1).astype(np.float32)


def raw_audit(meta,mu,tensor,te,indices,state,x,v,y,keys,w,old_errors,archive_scores):
    rows,means,tensors=[],[],[]
    for pos in indices:
        row=meta.iloc[te[pos]]
        raw=(prep.DATA/row.file).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==row.sha256
        ts,fx,fy,fz,tm,px,py=[prep.published_vector(raw,k) for k in prep.FIELD_NAMES]
        force=np.column_stack((fx,fy,fz))
        starts,lo,hi=prep.stable_windows(ts,force,tm,np.column_stack((px,py)))
        mid=len(starts)//2
        assert (lo,hi,len(starts),starts[mid],starts[mid]+prep.LENGTH)==(
            row.stable_start,row.stable_stop,row.n_stable_windows,row.start_sample,row.stop_sample_exclusive)
        for j,start in enumerate(starts):
            m,t=packet_features(force[start:start+prep.LENGTH])
            if j==mid:
                np.testing.assert_array_equal(m,mu[te[pos]])
                np.testing.assert_array_equal(t,tensor[te[pos]])
            means.append(m);tensors.append(t)
            rows.append(dict(file=row.file,run=row.run,target_index=pos,offset_from_central=j-mid,
                             start=start,old_wrong=bool(old_errors[pos])))
    arr=exp.encode_raw(np.stack(tensors),np.stack(means),state,False)
    df=pd.DataFrame(rows)
    central=df.offset_from_central==0
    ids=df.loc[central,"target_index"].to_numpy()
    np.testing.assert_allclose(arr[central],v[ids],rtol=2e-5,atol=1e-4)
    s=exp.readout(x,arr,y,keys)
    maxdiff=float(np.max(abs(s[:,central]-archive_scores[:,ids])))
    np.testing.assert_allclose(s[:,central],archive_scores[:,ids],rtol=1e-4,atol=1e-4)
    df["gap"]=fuse_gap(s,w)
    df["measured_prediction"]=exp.fuse(s,w).argmax(1)
    csv(df,"T5早期全部稳定窗口核验.csv")
    return dict(sha_and_source_arrays_verified=len(indices),total_windows=len(rows),max_score_replay_error=maxdiff)


def main():
    torch.set_num_threads(1)
    paths=old_paths(5)
    meta,mu,tensor=exp.data()
    q=np.load(old.HERE/"process_conditions.npy")
    info=verified(paths["E"])
    _,keys,_=exp.params(5)
    with np.load(paths["E"]) as z,np.load(paths["boundary"]) as b:
        tr,te,y,x,v,w=[z[k] for k in ("tr","te","source_y","source_x","target_x","w")]
        scores={k:z["scores_"+k] for k in ("B","C","D","E")}
        pairs=b["real_normalized"]
        oldpred=b["pred_mono_42"]
        truth=meta.stage_code.to_numpy()[te]
        err=(truth==0)&(oldpred==1)
        for name in ("real","wear",*[f"{a}_{s}" for a in ("single","two","mono") for s in SEEDS]):
            np.testing.assert_array_equal((truth==0)&(b["pred_"+name]==1),err)
        state={k:z[k] for k in ("relative_scale","tensor_center","channel_scale","mean_center","mean_scale","core_center",
                                 "core_scale","M1","U1","M2","U2","M3","U3")}
    earlier=HERE.parent/"早晚期配对增强_同协议"/"同一文件预测与间隔.csv.gz"
    prior=pd.read_csv(earlier)
    for seed in SEEDS:
        check=prior[(prior.held==5)&(prior.seed==seed)].set_index("file").loc[meta.file.iloc[te]]
        for k in ("mono_late","mono_strict","mono_stage"):
            np.testing.assert_array_equal((truth==0)&(check[k].to_numpy()==1),err)
    assert int(err.sum())==24
    donors=meta.tool.to_numpy()[tr]
    d=meta.iloc[te][["file","run","wear","stage_code","stable_start","stable_stop","start_sample","stop_sample_exclusive"]].reset_index(drop=True)
    d["old_prediction"]=oldpred
    d["fixed_24"]=err
    d[["Fx_N","Fy_N","Fz_N"]]=mu[te]
    d[["path_fraction","feed"]]=q[te]
    d["global_gap"]=scores["E"][0,:,0]-scores["E"][0,:,1]
    d["core_gap"]=scores["E"][1,:,0]-scores["E"][1,:,1]
    d["fused_gap"]=fuse_gap(scores["E"],w)
    d["fused_direct_early_mid"]=exp.fuse(pairs,w)[:,0]
    d["global_direct_early_mid"]=pairs[0,:,0]
    d["core_direct_early_mid"]=pairs[1,:,0]
    for name,cols in (("global",slice(None,3)),("core",slice(3,None))):
        dist=cdist(v[:,cols],x[:,cols])
        ix=np.argsort(dist,kind="stable",axis=1)[:,:15]
        d[name+"_early_among_15"]=(y[ix]==0).sum(1)
        d[name+"_nearest_stage"]=y[ix[:,0]]
        d[name+"_nearest_source_file"]=meta.file.to_numpy()[tr[ix[:,0]]]
        for k in (0,1):
            d[f"{name}_closest_to_stage{k}"]=dist[:,y==k].min(1)
        bysource,_=fractions(x,v,y,donors,columns=cols)
        for j,tool in enumerate(np.unique(donors)):
            d[f"{name}_early_among_15_T{tool}"]=bysource[:,j]
    for j,trace in enumerate(info["shared"]["E"]["pseudo"],1):
        picked=np.full(len(v),-1)
        picked[trace["ids"]]=trace["labels"]
        d[f"alignment_round_{j}"]=picked
    controls={"original_E":scores["E"],"source_Tucker_B":scores["B"],"bounded_shift_C":scores["C"],"shared_D":scores["D"]}
    for power in (.5,1.):
        controls[f"same_E_weight_power_{power}"]=old.score_heads(x,v,y,sample_weights(y,donors,power),keys)
    narrow=tuple((c,4*g) for c,g in keys)
    controls["same_E_gamma_x4"]=exp.readout(x,v,y,narrow)
    row_by_arm=[]
    def control(name,p):
        row_by_arm.append(dict(arm=name,old24_now_early=int((p[err]==0).sum()),
            original_correct15_now_wrong=int(((p!=0)&(truth==0)&~err).sum()),
            early_correct=int(((p==0)&(truth==0)).sum()),middle_to_early=int(((p==0)&(truth==1)).sum()),
            late_correct=int(((p==2)&(truth==2)).sum()),acc=float(100*np.mean(p==truth))))
        d["pred_"+name]=p
    frozen_gate=oldpred==2
    for name,s in controls.items():
        control(name,np.where(frozen_gate,2,(fuse_gap(s,w)<0).astype(int)))
    for term in ("global_gap","core_gap","global_direct_early_mid","core_direct_early_mid","fused_direct_early_mid"):
        control(term,np.where(frozen_gate,2,(d[term].to_numpy()<0).astype(int)))
    csv(row_by_arm,"T5判决环节控制实验.csv")
    csv(d[d.stage_code==0],"T5全部39个早期逐文件.csv")
    csv(d[d.fixed_24],"T5反复误判的24个文件.csv")
    summaries=[]
    for name,mask in (("wrong24",err),("correct15",(truth==0)&~err),("all_middle",truth==1)):
        s=d[mask]
        summaries.append(dict(group=name,files=len(s),min_wear=s.wear.min(),max_wear=s.wear.max(),
            global_favours_early=int((s.global_gap>0).sum()),core_favours_early=int((s.core_gap>0).sum()),
            median_global_gap=s.global_gap.median(),median_core_gap=s.core_gap.median(),median_fused_gap=s.fused_gap.median(),
            global_majority=int((s.global_early_among_15>=8).sum()),core_majority=int((s.core_early_among_15>=8).sum()),
            global_15_both=int(((s.global_early_among_15_T4==15)&(s.global_early_among_15_T6==15)).sum()),
            median_global_early15=s.global_early_among_15.median(),median_core_early15=s.core_early_among_15.median(),
            picked_final_early=int((s.alignment_round_2==0).sum()),picked_final_middle=int((s.alignment_round_2==1).sum())))
    csv(summaries,"T5局部支持与伪标签覆盖.csv")
    raw=raw_audit(meta,mu,tensor,te,np.flatnonzero(truth==0),state,x,v,y,keys,w,err,scores["E"])
    old.write_json(OUT/"diagnostic_audit.json",dict(**raw,fixed_errors=24,verified_prior=old.base.digest(earlier),
        late_fraction=len(np.flatnonzero(y==2))/len(y),source_counts=np.bincount(y).tolist(),weight=float(w)))
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
