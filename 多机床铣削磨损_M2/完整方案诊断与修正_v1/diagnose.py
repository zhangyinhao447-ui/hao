"""Post-hoc controls on the original experiment, without training changes to the archived runs."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from pair_readout import HERE,exp,old,gen,verified,margins,votes,metrics,write_table,anchored_coordinates
from run_augmentation import fold_banks


def main():
    torch.set_num_threads(1)
    meta,mu,tensor=exp.data()
    process=np.load(old.HERE/"process_conditions.npy")
    budgets,transfer,errors,mass,mono,details=[],[],[],[],[],[]
    for held in (4,5,6):
        print(f"diagnostics T{held}",flush=True)
        path=exp.OUT/f"baseline_T{held}.npz"
        info=verified(path)
        spec,keys,rank=exp.params(held)
        with np.load(path) as z:
            tr,te,y,w=z["tr"],z["te"],z["source_y"],float(z["w"])
            x,v=z["source_x"],z["target_x"]
            score={k:z["scores_"+k] for k in "BDE"}
            banks,draws=fold_banks(z,meta,process,held)
            state={f"{n}{i}":z[f"{n}{i}"] for n in "MU" for i in range(1,4)}
        truth=meta.stage_code.to_numpy()[te]; domain=meta.tool.to_numpy()[tr]
        for count in (8,16,32):
            for seed in gen.SEEDS:
                prev=exp.M2/"Tucker真实样本对照"/"folds"/f"T{held}_k{count}_s{seed}.npz"
                with np.load(prev) as small:
                    ss=small["tr"]; np.testing.assert_array_equal(te,small["ev"])
                    pred=small["pred"][small["arms"].tolist().index("means_tucker")]
                budgets.append(dict(tool=held,per_cell=count,seed=seed,mode="old_small_gate",**metrics(truth,pred)))
                labels=meta.stage_code.to_numpy()[ss]; groups=meta.tool.to_numpy()[ss]
                f=exp.tensors_for_fold(mu,tensor,ss,te,labels,groups,rank)
                h=exp.readout(*f.baseline,labels,keys)
                budgets.append(dict(tool=held,per_cell=count,seed=seed,mode="matched_small_new_readout",**metrics(truth,exp.fuse(h,w).argmax(1))))
        for name,ww in (("full_old_w",spec["weight"]),("full_new_w",w)):
            budgets.append(dict(tool=held,per_cell="all",seed=0,mode=name,**metrics(truth,exp.fuse(score["B"],ww).argmax(1))))
        base=exp.tensors_for_fold(mu,tensor,tr,te,y,domain,rank)
        identity={**state,**{f"M{j}":np.eye(tensor.shape[j]) for j in range(1,4)}}
        for name,st in (("E_basis_without_map",identity),):
            xs,vs,_=anchored_coordinates(base,st,1.)
            score[name]=exp.readout(xs,vs,y,keys)
        for arm,s in score.items():
            for name,pred in (("fused",exp.fuse(s,w).argmax(1)),("core",s[1].argmax(1)),("global",s[0].argmax(1))):
                transfer.append(dict(tool=held,arm=arm,branch=name,**metrics(truth,pred)))
        r=info["shared"]["E"]["pseudo"][-1]
        sel=np.asarray(r["ids"]); p=np.asarray(r["labels"])
        for k in range(3):
            idx=sel[p==k]; affected=(truth==k)&(exp.fuse(score["B"],w).argmax(1)==k)&(exp.fuse(score["E"],w).argmax(1)!=k)
            details.append(dict(tool=held,stage=k,source_examples=int((y==k).sum()),target_true=int((truth==k).sum()),
                         target_pseudo=len(idx),target_pseudo_correct=int((truth[idx]==k).sum()),
                         new_errors_vs_B=int(affected.sum()),among_chosen=int(affected[idx].sum())))
        real=margins(x,v,y,np.ones(len(y)),keys)
        base_pair=real.raw/real.scale
        np.testing.assert_allclose(votes(base_pair),score["E"],atol=1e-5,rtol=1e-5)
        with np.load(exp.OUT/f"F_T{held}.npz") as f:
            left,right,alpha=f["left"],f["right"],f["wear_fraction"]
        mapper={i:j for j,i in enumerate(tr)}
        repeat=x[[mapper[i] for i in np.where(alpha<.5,left,right)]]
        for seed in gen.SEEDS:
            print(f"T{held}: margins {seed}",flush=True)
            with np.load(exp.OUT/f"H_T{held}.npz") as h, np.load(exp.OUT/f"G_T{held}.npz") as g:
                hf=h[f"samples_mono_{seed}"]; gf=g[f"samples_two_{seed}"]
                hs=h[f"scores_mono_{seed}"]; gs=g[f"scores_two_{seed}"]
            yy=np.r_[y,np.full(len(hf),2,dtype=int)]
            aug=margins(np.vstack((x,hf)),v,yy,np.ones(len(yy)),keys)
            pair=aug.raw/aug.scale
            np.testing.assert_allclose(votes(pair),hs,atol=1e-5,rtol=1e-5)
            head=lambda z:exp.fuse(z,w)
            init=head(score["E"]); end=head(hs); no=head(gs)
            variants={"real":init,"H":end,"real_global_H_core":head(np.stack((score["E"][0],hs[1]))),
                      "H_global_real_core":head(np.stack((hs[0],score["E"][1]))),
                      "H_boundary_real_scales":head(votes(aug.raw/real.scale)),
                      "real_boundary_H_scales":head(votes(real.raw/aug.scale)),
                      "H_scale_real_records_only":head(votes(aug.raw/aug.measured_scale))}
            for b,name in enumerate(("01","02","12")):
                mixed=pair.copy(); mixed[:,:,b]=base_pair[:,:,b]
                variants["H_replace_"+name]=head(votes(mixed))
            if seed==42:
                dup=margins(np.vstack((x,repeat)),v,yy,np.ones(len(yy)),keys)
                variants["repeat_real_late"]=head(votes(dup.raw/dup.scale))
            for name,sc in variants.items():
                mass.append(dict(tool=held,seed=seed,model=name,**metrics(truth,sc.argmax(1))))
            delta=head(pair-base_pair)
            for k in np.flatnonzero((truth==0)&((init.argmax(1)!=end.argmax(1))|(no.argmax(1)!=end.argmax(1)))):
                a=np.argsort(-no[k]); b=np.argsort(-end[k])
                errors.append(dict(tool=held,seed=seed,file=meta.file.iloc[te[k]],truth=int(truth[k]),
                          E=int(init[k].argmax()),two=int(no[k].argmax()),H=int(end[k].argmax()),
                          E_gap01=init[k,0]-init[k,1],two_gap01=no[k,0]-no[k,1],H_gap01=end[k,0]-end[k,1],
                          delta01=delta[k,0],delta02_part=delta[k,1]/2,delta12_part=-delta[k,2]/2,
                          no_topgap=no[k,a[0]]-no[k,a[1]],on_topgap=end[k,b[0]]-end[k,b[1]]))
            for donor,bank,draw in zip([b.tool for b in banks],banks,draws):
                cond=draw["cond"]; mask=np.concatenate([d["donor"] for d in draws])==donor
                from scipy.spatial.distance import cdist
                gap=cond[None,:,2]-cond[:,None,2]
                use=(gap>=gen.MIN_SPAN/bank.wear_sd)&(cdist(cond[:,:2],cond[:,:2])<=gen.Q_MAX)
                for name,values in (("two",gf[mask]),("H",hf[mask])):
                    r=values@bank.rcoef/bank.wear_sd
                    slack=.5*gap[use]-(r[None,:]-r[:,None])[use]
                    mono.append(dict(tool=held,source=donor,seed=seed,model=name,pairs=len(slack),
                          hinge_active=int((slack>0).sum()),inversions=int(((r[None,:]-r[:,None])[use]<=0).sum()),
                          hinge=float(slack.clip(0).mean()),mean_shift_rms=float(np.mean((gf[mask]-hf[mask])**2)**.5)))
    for rows,name in [(budgets,"训练预算与融合权重复核.csv"),(transfer,"共享表示消融.csv"),(details,"阶段中心覆盖与错配.csv"),
                      (errors,"早期改判间隔逐文件.csv"),(mass,"三条边界反事实.csv"),(mono,"单调损失激活核验.csv")]:
        write_table(rows,name)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
