"""Fit all outer readouts from the original source records and their fixed augmentation plans."""
import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from boundary import HERE, PREV, OUT, SEEDS, MarginSVM, protect, wear_projection, decisions, late_y
from boundary import audit, local, metadata, source_lock, fold_banks, save_arrays, digest, fuse_margins


def run(held):
    meta,process=metadata()
    b,_,plan=audit.fold(held)
    sx,v,y,tr,te=[b[k] for k in ("source_x","target_x","source_y","tr","te")]
    banks,_=fold_banks(b,meta,process,held)
    cfg=source_lock(held)
    assert set(cfg["sources"])=={bank.tool for bank in banks}=={4,5,6}-{held}
    assert np.isin(plan["left"],tr).all() and np.isin(plan["right"],tr).all()
    _,keys,_=local.exp.params(held)
    side=audit.data(PREV.parent/"T5早中期误判_仅晚期校正"/"results"/f"fit_T{held}_s0.npz")["side"]
    yy=late_y(y,len(plan["donor"]))
    w=float(b["w"])
    assert w==cfg["weight"]
    def fit_head(col,tag,fake):
        xx=sx[:,col] if fake is None else np.vstack((sx[:,col],fake))
        head=MarginSVM(xx,y if fake is None else yy,keys[tag])
        return head,head.raw(v[:,col])

    real_mu,real_mu_raw=fit_head(slice(None,3),0,None)
    real_c,real_c_raw=fit_head(slice(3,None),1,None)
    real_m=fuse_margins(real_mu_raw/real_mu.scale,real_c_raw/real_c.scale,w)
    for seed in SEEDS:
        previous=PREV/"results"/f"comparison_T{held}_s{seed}.npz"
        z=audit.data(previous)
        old=z["features_mono"]
        new=z["features_revised"]
        np.testing.assert_array_equal(old[:,:3],new[:,:3])
        mu,mu_raw=fit_head(slice(None,3),0,old[:,:3])
        old_head,old_raw=fit_head(slice(3,None),1,old[:,3:])
        new_head,new_raw=fit_head(slice(3,None),1,new[:,3:])
        global_margin=mu_raw/mu.scale
        def joined(raw,scale):
            return fuse_margins(global_margin,raw/scale,w)
        active=old_head.active[len(y):]
        proposed=new[:,3:].copy()
        true_score=np.empty(len(new))
        for bank in banks:
            mask=plan["donor"]==bank.tool
            proposed[mask]=wear_projection(old[mask,3:],new[mask,3:],plan["wear_x"][mask,3:],
                                           bank.glimit[3:],bank.rcoef[3:])
            true_score[mask]=old[mask]@bank.rcoef+bank.rbias
        corrected,step=protect(old_head,old[:,3:],proposed,len(y))
        fixed=np.column_stack((new[:,:3],corrected))
        assert np.isfinite(fixed).all()
        fixed_head,fixed_raw=fit_head(slice(3,None),1,corrected)
        np.testing.assert_array_equal(fixed[:,:3],new[:,:3])
        all_margins=dict(real=real_m,mono=joined(old_raw,old_head.scale),revised=joined(new_raw,new_head.scale),
                         new_raw_old_scale=joined(new_raw,old_head.scale),old_raw_new_scale=joined(old_raw,new_head.scale),
                         protected=joined(fixed_raw,old_head.scale),protected_native=joined(fixed_raw,fixed_head.scale))
        for arm in ("wear","single"):
            f=z["features_"+arm]
            mh,mr=fit_head(slice(None,3),0,f[:,:3])
            ch,cr=fit_head(slice(3,None),1,f[:,3:])
            all_margins[arm]=fuse_margins(mr/mh.scale,cr/ch.scale,w)
        for arm,cores in (("only_sv_changed",np.where(active[:,None],new[:,3:],old[:,3:])),
                          ("only_non_sv_changed",np.where(active[:,None],old[:,3:],new[:,3:])),
                          ("wear_constraint_only",proposed)):
            h,raw=fit_head(slice(3,None),1,cores)
            all_margins[arm]=joined(raw,h.scale)
        for arm in ("real","wear","single","mono","revised"):
            np.testing.assert_array_equal(decisions(all_margins[arm],side),z["pred_"+arm])
        old_at_new=old_head.raw(new[:,3:])
        old_at_final=old_head.raw(corrected)
        # Check preservation of the old dual on the corrected design, not just on the target.
        aug_kernel=old_head.kernel(np.vstack((sx[:,3:],corrected)))
        active_ids=old_head.svc.support_
        # For a precomputed SVC the old decision function reads exactly the support columns.
        np.testing.assert_array_equal(old_head.active[len(y):] & (step>0),np.zeros(len(step),bool))
        same_dual_train=old_head.svc.decision_function(aug_kernel)
        np.testing.assert_allclose(same_dual_train[active_ids],old_head.train_raw[active_ids],atol=2e-9)
        if (step>0).any():
            assert (same_dual_train[len(y):][step>0,1:]<=-1.001+1e-9).all()
        records=[]
        for bank in banks:
            use=plan["donor"]==bank.tool
            np.testing.assert_allclose(fixed[use]@bank.rcoef+bank.rbias,true_score[use],atol=2e-7,rtol=0)
            for name,points in (("mono",old),("revised",new),("wear_constraint_only",np.column_stack((new[:,:3],proposed))),
                                ("protected",fixed)):
                stats=bank.order_stats(points[use],plan["cond"][use])
                records.append(dict(held=held,seed=seed,donor=bank.tool,method=name,**stats,
                    max_abs_old_wear_score_change_um=float(np.max(abs(points[use]@bank.rcoef+bank.rbias-true_score[use])))))
        root=OUT/f"boundary_T{held}_s{seed}.npz"
        values=dict(tr=tr,te=te,side=side,donor=plan["donor"],features_protected=fixed,spec_protected=z["spec_revised"],
                    support=active,step=step,raw_global=mu_raw,scale_global=mu.scale,raw_old=old_raw,scale_old=old_head.scale,
                    raw_new=new_raw,scale_new=new_head.scale,raw_protected=fixed_raw,scale_protected=fixed_head.scale,
                    ref_raw_at_old=old_head.train_raw[len(y):],ref_raw_at_new=old_at_new,ref_raw_at_final=old_at_final,
                    wear_projected=proposed,refit_raw_max=np.max(abs(fixed_raw-old_raw)))
        values.update({"margins_"+k:m for k,m in all_margins.items()})
        save_arrays(root,values,dict(held=held,seed=seed,source_tools=cfg["sources"],source_dependency=digest(previous),
                    rule=digest(HERE/"boundary.py"),runner=digest(HERE/"fit_outer.py"),order=records))
        print(f"T{held}, seed {seed}: {active.sum()}/{len(active)} synthetic support vectors; "
              f"{(step>0).sum()} cores updated; max refit margin drift {np.max(abs(fixed_raw-old_raw)):.6f}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=(4,5,6))
    with threadpool_limits(limits=1):
        run(p.parse_args().held)
